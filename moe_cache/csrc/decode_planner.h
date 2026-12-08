// Compact native 2Q/LRU decode planner.
//
// Mirrors ``moe_cache.cache_manager.TwoQPolicy`` / ``LRUPolicy`` exactly:
//   * new keys enter probation (the single LRU queue for the LRU policy);
//   * a probation hit promotes the key to protected;
//   * protected overflow demotes its LRU entry back to probation;
//   * victims are the first unpinned entry of probation then protected.
//
// All hot-path metadata is flat: one ``loc[num_layers * num_experts]`` tier
// table, one slot->key table, and a fixed doubly linked queue per policy
// queue.  A free-slot stack avoids the 240..620 element scan on every miss.
//
// The header is deliberately CUDA-free so it can also be unit-tested through
// the CPU DLL.  The CUDA translation unit adds the H2D + fused W4A16 launch.

#pragma once

#include <stdint.h>
#include <string.h>

#include <algorithm>
#include <vector>

namespace moe_planner {

struct Stats {
    int64_t hits;
    int64_t misses;
    int64_t evictions;
    int64_t admissions;
    int64_t l2_misses;
    int64_t l3_misses;
};

struct EvictedKey {
    int layer;
    int expert;
};

class DecodePlanner {
  public:
    DecodePlanner(int num_layers,
                  int num_experts,
                  int n_slots,
                  int policy,
                  float probation_ratio,
                  bool balanced = false,
                  int target_per_layer = 0,
                  int n_scratch = 0,
                  int stream_promote_after = 4)
        : num_layers_(std::max(1, num_layers)),
          num_experts_(std::max(1, num_experts)),
          n_slots_(std::max(1, n_slots)),
          policy_(policy == 0 ? 0 : 1),
          balanced_(balanced),
          target_per_layer_(target_per_layer > 0
                                ? target_per_layer
                                : std::max(1, n_slots / std::max(1, num_layers))),
          n_scratch_(std::max(0, n_scratch)),
          stream_promote_after_(std::max(1, stream_promote_after)) {
        const int keys = num_layers_ * num_experts_;
        loc_.assign(static_cast<size_t>(keys), 3);
        slot_of_.assign(static_cast<size_t>(keys), -1);
        l2_flag_.assign(static_cast<size_t>(keys), 0);
        slot_layer_.assign(static_cast<size_t>(n_slots_), -1);
        slot_expert_.assign(static_cast<size_t>(n_slots_), -1);
        slot_state_.assign(static_cast<size_t>(n_slots_), 0);
        slot_pinned_.assign(static_cast<size_t>(n_slots_), 0);
        q_of_.assign(static_cast<size_t>(n_slots_), -1);
        q_prev_.assign(static_cast<size_t>(n_slots_), -1);
        q_next_.assign(static_cast<size_t>(n_slots_), -1);
        in_plan_.assign(static_cast<size_t>(n_slots_), 0);
        layer_count_.assign(static_cast<size_t>(num_layers_), 0);
        stream_seen_.assign(static_cast<size_t>(keys), 0);
        reset_queues();
        reset_slots(true);
        if (policy_ == 1) {
            probation_cap_ = std::max(1, static_cast<int>(
                                             probation_ratio * n_slots_ + 0.5f));
            protected_cap_ = std::max(1, n_slots_ - probation_cap_);
        } else {
            probation_cap_ = n_slots_;
            protected_cap_ = 0;
        }
    }

    int num_layers() const { return num_layers_; }
    int num_experts() const { return num_experts_; }
    int n_slots() const { return n_slots_; }
    int policy() const { return policy_; }
    int probation_cap() const { return probation_cap_; }
    int protected_cap() const { return protected_cap_; }
    int probation_size() const { return q_size_[0]; }
    int protected_size() const { return q_size_[1]; }
    int l1_used() const { return populated_; }
    int free_count() const { return static_cast<int>(free_.size()); }
    const int8_t* loc() const { return loc_.data(); }
    int8_t* loc() { return loc_.data(); }

    // ------------------------------------------------------------- lifecycle
    // Drop every L1 resident.  L2 membership (``l2_flag_``) is preserved, so
    // ``loc`` returns to 2 for the pinned L2 working set and 3 elsewhere.
    void reset() {
        reset_queues();
        reset_slots(true);
        for (int i = 0; i < num_layers_ * num_experts_; ++i) {
            loc_[i] = l2_flag_[i] ? 2 : 3;
        }
        slot_of_.assign(slot_of_.size(), -1);
        layer_count_.assign(layer_count_.size(), 0);
        stream_seen_.assign(stream_seen_.size(), 0);
        scratch_next_ = 0;
        populated_ = 0;
    }

    void set_l2(int layer, int expert, int in_l2) {
        if (!valid_key(layer, expert)) return;
        const int k = layer * num_experts_ + expert;
        l2_flag_[k] = in_l2 ? 1 : 0;
        if (slot_of_[k] < 0) loc_[k] = in_l2 ? 2 : 3;
    }

    void set_pinned(int layer, int expert, int pinned) {
        if (!valid_key(layer, expert)) return;
        const int slot = slot_of_[layer * num_experts_ + expert];
        if (slot >= 0) slot_pinned_[slot] = pinned ? 1 : 0;
    }

    int pinned_count() const {
        int n = 0;
        for (int i = 0; i < n_slots_; ++i) n += slot_pinned_[i] ? 1 : 0;
        return n;
    }

    // Rebuild from the Python manager (clear_l1 / policy change / test hooks).
    // ``order`` lists resident slots in Python's ``iter_keys()`` order and
    // ``queue_id`` is 0=probation(LRU) or 1=protected for each slot.
    void sync(const int8_t* loc,
              const int32_t* slot_layer,
              const int32_t* slot_expert,
              const int8_t* slot_state,
              const int8_t* slot_pinned,
              const int32_t* order,
              const int8_t* queue_id,
              int n_order) {
        reset_queues();
        reset_slots(false);
        slot_of_.assign(slot_of_.size(), -1);
        layer_count_.assign(layer_count_.size(), 0);
        stream_seen_.assign(stream_seen_.size(), 0);
        scratch_next_ = 0;
        populated_ = 0;
        for (int i = 0; i < num_layers_ * num_experts_; ++i) {
            loc_[i] = loc[i];
            l2_flag_[i] = loc[i] == 2 ? 1 : 0;
        }
        for (int s = 0; s < n_slots_; ++s) {
            slot_layer_[s] = slot_layer[s];
            slot_expert_[s] = slot_expert[s];
            slot_state_[s] = slot_state[s] ? 1 : 0;
            slot_pinned_[s] = slot_pinned[s] ? 1 : 0;
            if (slot_state_[s] && slot_layer_[s] >= 0 &&
                slot_expert_[s] >= 0) {
                const int k = slot_layer_[s] * num_experts_ + slot_expert_[s];
                slot_of_[k] = s;
                ++layer_count_[slot_layer_[s]];
                ++populated_;
            }
        }
        // Rebuild the queue links in the exact order Python reported.
        if (order != nullptr && n_order > 0) {
            for (int i = 0; i < n_order; ++i) {
                const int s = order[i];
                if (s < 0 || s >= n_slots_ || !slot_state_[s]) continue;
                const int q = queue_id != nullptr && queue_id[i] ? 1 : 0;
                push_back(q, s);
            }
        }
        // Any resident slot Python did not list goes to the head of probation;
        // this only happens for a partially synchronised external manager.
        for (int s = 0; s < n_slots_; ++s) {
            if (slot_state_[s] && q_of_[s] < 0) push_back(0, s);
        }
        free_.clear();
        for (int s = 0; s < n_slots_; ++s) {
            if (!slot_state_[s]) free_.push_back(s);
        }
    }

    // Export the full state for Python-side snapshots.  ``queue_pos`` is the
    // 0-based position inside the slot's queue.
    void export_state(int8_t* loc,
                      int32_t* slot_layer,
                      int32_t* slot_expert,
                      int8_t* slot_state,
                      int8_t* slot_pinned,
                      int8_t* queue_id,
                      int32_t* queue_pos,
                      int32_t* free_ids,
                      int* out_free_count) const {
        for (int i = 0; i < num_layers_ * num_experts_; ++i) loc[i] = loc_[i];
        for (int s = 0; s < n_slots_; ++s) {
            slot_layer[s] = slot_layer_[s];
            slot_expert[s] = slot_expert_[s];
            slot_state[s] = slot_state_[s];
            slot_pinned[s] = slot_pinned_[s];
            queue_id[s] = static_cast<int8_t>(q_of_[s]);
            queue_pos[s] = -1;
        }
        for (int q = 0; q < 2; ++q) {
            int pos = 0;
            for (int s = q_head_[q]; s >= 0; s = q_next_[s]) {
                queue_pos[s] = pos++;
            }
        }
        for (size_t i = 0; i < free_.size(); ++i) free_ids[i] = free_[i];
        *out_free_count = static_cast<int>(free_.size());
    }

    int8_t tier(int layer, int expert) const {
        if (!valid_key(layer, expert)) return 3;
        return loc_[layer * num_experts_ + expert];
    }

    int slot_for(int layer, int expert) const {
        if (!valid_key(layer, expert)) return -1;
        return slot_of_[layer * num_experts_ + expert];
    }

    // -------------------------------------------------------------- planning
    // Classify without mutating.  ``out_slot`` is -1 for a miss.  A hit
    // returns the resident slot.
    void classify(int layer, const int32_t* experts, int n, int32_t* out_slot,
                  int8_t* out_hit) const {
        for (int i = 0; i < n; ++i) {
            const int e = experts[i];
            const int s = slot_for(layer, e);
            out_slot[i] = s;
            out_hit[i] = s >= 0 ? 1 : 0;
        }
    }

    // Commit a plan.  ``out_slot`` receives the destination slot for every
    // expert (hit or admitted), ``out_evicted`` the evicted key per admitted
    // expert (-1 when a free slot was used).  Returns 0, or 1 when no
    // evictable slot exists (all pinned).
    int plan(int layer,
             const int32_t* experts,
             int n,
             int32_t* out_slot,
             int8_t* out_hit,
             int8_t* out_tier,
             int8_t* out_scratch,
             EvictedKey* out_evicted,
             Stats* stats) {
        Stats local{};
        bool failed = false;
        // Protect every current hit for the duration of this plan.  Without
        // this, admitting an earlier miss (e.g. expert 3) could evict a later
        // expert in the same top-k batch (e.g. expert 7) that the caller
        // classified as a hit and therefore staged no host payload for.
        // Python's ``lookup`` marks hit slots busy for exactly this reason.
        int batch_hits = 0;
        for (int i = 0; i < n; ++i) {
            const int slot = slot_for(layer, experts[i]);
            if (slot >= 0 && slot_state_[slot]) {
                in_plan_[slot] = 1;
                ++batch_hits;
            }
        }
        // Misses that fit in this layer's share replace stale residents; only
        // the overflow beyond ``target - hits`` is streamed through scratch.
        // This keeps the working set tracking current routing instead of
        // freezing the first residents loaded after prefill.
        int admit_budget =
            balanced_ ? std::max(0, target_per_layer_ - batch_hits) : n;
        for (int i = 0; i < n; ++i) {
            const int e = experts[i];
            if (out_scratch != nullptr) out_scratch[i] = 0;
            if (!valid_key(layer, e)) {
                out_slot[i] = -1;
                out_hit[i] = 0;
                out_tier[i] = 3;
                out_evicted[i] = {-1, -1};
                continue;
            }
            const int k = layer * num_experts_ + e;
            const int source = l2_flag_[k] ? 2 : 3;
            int slot = slot_of_[k];
            if (slot >= 0 && slot_state_[slot]) {
                on_hit(slot);
                stream_seen_[k] = 0;
                out_slot[i] = slot;
                out_hit[i] = 1;
                out_tier[i] = 1;
                out_evicted[i] = {-1, -1};
                ++local.hits;
                continue;
            }

            // Layer-balanced admission: fill this layer's share with the
            // current misses (replacing stale residents), then stream the
            // overflow through the wave-ring scratch instead of churning the
            // resident set.  Repeated streamed misses promote after
            // ``stream_promote_after`` so a cold expert can still take over a
            // stale resident slot.
            bool stream = false;
            bool force_admit = false;
            if (balanced_ && n_scratch_ > 0) {
                if (admit_budget > 0) {
                    --admit_budget;
                    stream_seen_[k] = 0;
                } else if (stream_seen_[k] + 1 >= stream_promote_after_) {
                    stream_seen_[k] = 0;
                    force_admit = true;
                } else {
                    ++stream_seen_[k];
                    stream = true;
                }
            }
            int dest = -1;
            if (force_admit) {
                dest = force_acquire(layer);
                if (dest < 0) {
                    // Every resident of this layer is a current hit (or
                    // pinned), so there is nothing to replace; stream instead.
                    stream = true;
                }
            }
            if (stream) {
                const int s = scratch_next_ % n_scratch_;
                scratch_next_ = (scratch_next_ + 1) % n_scratch_;
                out_slot[i] = s;
                out_hit[i] = 0;
                out_tier[i] = static_cast<int8_t>(source);
                if (out_scratch != nullptr) out_scratch[i] = 1;
                out_evicted[i] = {-1, -1};
                ++local.misses;
                if (source == 2) {
                    ++local.l2_misses;
                } else {
                    ++local.l3_misses;
                }
                continue;
            }

            if (dest < 0) dest = acquire_slot(layer);
            if (dest < 0) {
                out_slot[i] = -1;
                out_hit[i] = 0;
                out_tier[i] = loc_[k];
                out_evicted[i] = {-1, -1};
                failed = true;
                continue;
            }
            slot = dest;
            EvictedKey evicted{-1, -1};
            if (slot_state_[slot]) {
                const int ev_layer = slot_layer_[slot];
                const int ev_expert = slot_expert_[slot];
                evicted = {ev_layer, ev_expert};
                const int ev_key = ev_layer * num_experts_ + ev_expert;
                slot_of_[ev_key] = -1;
                loc_[ev_key] = l2_flag_[ev_key] ? 2 : 3;
                on_remove(slot);
                stream_seen_[ev_key] = 0;
                if (ev_layer >= 0) --layer_count_[ev_layer];
                --populated_;
                ++local.evictions;
            }
            slot_layer_[slot] = layer;
            slot_expert_[slot] = e;
            slot_state_[slot] = 1;
            slot_pinned_[slot] = 0;
            slot_of_[k] = slot;
            loc_[k] = 1;
            on_insert(slot);
            stream_seen_[k] = 0;
            ++layer_count_[layer];
            ++populated_;
            ++local.admissions;
            if (source == 2) {
                ++local.l2_misses;
            } else {
                ++local.l3_misses;
            }
            out_slot[i] = slot;
            out_hit[i] = 0;
            out_tier[i] = static_cast<int8_t>(source);
            out_evicted[i] = evicted;
            ++local.misses;
        }
        if (stats != nullptr) *stats = local;
        for (int s = 0; s < n_slots_; ++s) in_plan_[s] = 0;
        return failed ? 1 : 0;
    }

  private:
    bool valid_key(int layer, int expert) const {
        return layer >= 0 && layer < num_layers_ && expert >= 0 &&
               expert < num_experts_;
    }

    void reset_queues() {
        for (int q = 0; q < 2; ++q) {
            q_head_[q] = -1;
            q_tail_[q] = -1;
            q_size_[q] = 0;
        }
    }

    void reset_slots(bool clear_free) {
        for (int s = 0; s < n_slots_; ++s) {
            slot_layer_[s] = -1;
            slot_expert_[s] = -1;
            slot_state_[s] = 0;
            slot_pinned_[s] = 0;
            q_of_[s] = -1;
            q_prev_[s] = -1;
            q_next_[s] = -1;
            in_plan_[s] = 0;
        }
        populated_ = 0;
        if (clear_free) {
            free_.clear();
            for (int s = 0; s < n_slots_; ++s) free_.push_back(s);
        }
    }

    void unlink(int s) {
        const int q = q_of_[s];
        if (q < 0) return;
        const int prev = q_prev_[s];
        const int next = q_next_[s];
        if (prev >= 0) {
            q_next_[prev] = next;
        } else {
            q_head_[q] = next;
        }
        if (next >= 0) {
            q_prev_[next] = prev;
        } else {
            q_tail_[q] = prev;
        }
        q_prev_[s] = -1;
        q_next_[s] = -1;
        q_of_[s] = -1;
        --q_size_[q];
    }

    void push_back(int q, int s) {
        if (s < 0 || s >= n_slots_ || q < 0 || q > 1) return;
        if (q_of_[s] >= 0) unlink(s);
        q_prev_[s] = q_tail_[q];
        q_next_[s] = -1;
        if (q_tail_[q] >= 0) {
            q_next_[q_tail_[q]] = s;
        } else {
            q_head_[q] = s;
        }
        q_tail_[q] = s;
        q_of_[s] = static_cast<int8_t>(q);
        ++q_size_[q];
    }

    void move_to_back(int s) {
        const int q = q_of_[s];
        if (q < 0) return;
        if (q_tail_[q] == s) return;
        unlink(s);
        push_back(q, s);
    }

    void on_hit(int s) {
        if (policy_ == 0) {
            move_to_back(s);
            return;
        }
        if (q_of_[s] == 0) {
            unlink(s);
            push_back(1, s);
            demote_overflow();
        } else if (q_of_[s] == 1) {
            move_to_back(s);
        }
    }

    void demote_overflow() {
        while (q_size_[1] > protected_cap_) {
            int victim = -1;
            for (int s = q_head_[1]; s >= 0; s = q_next_[s]) {
                if (!slot_pinned_[s]) {
                    victim = s;
                    break;
                }
            }
            if (victim < 0) return;
            unlink(victim);
            push_back(0, victim);
        }
    }

    void on_insert(int s) { push_back(0, s); }

    void on_remove(int s) {
        unlink(s);
        q_prev_[s] = -1;
        q_next_[s] = -1;
    }

    int acquire_slot(int layer) {
        while (!free_.empty()) {
            const int s = free_.back();
            free_.pop_back();
            if (!slot_state_[s] && !in_plan_[s]) {
                in_plan_[s] = 1;
                return s;
            }
        }
        if (balanced_) {
            const int victim = balanced_victim(layer);
            if (victim >= 0) {
                in_plan_[victim] = 1;
                return victim;
            }
        }
        // Victim search: probation first, then protected, skipping pinned and
        // slots reserved by this same plan.
        for (int q = 0; q < 2; ++q) {
            for (int s = q_head_[q]; s >= 0; s = q_next_[s]) {
                if (slot_pinned_[s] || in_plan_[s]) continue;
                in_plan_[s] = 1;
                return s;
            }
        }
        return -1;
    }

    // First resident slot of ``layer`` in LRU order (probation then protected).
    int lru_in_layer(int layer) const {
        for (int q = 0; q < 2; ++q) {
            for (int s = q_head_[q]; s >= 0; s = q_next_[s]) {
                if (slot_layer_[s] != layer) continue;
                if (slot_pinned_[s] || in_plan_[s]) continue;
                return s;
            }
        }
        return -1;
    }

    // Layer-balanced admission for an L1 arena smaller than layers*top_k.
    // Equalise every layer down to ``target_per_layer`` first, then recycle
    // the current layer's own LRU slot.  This keeps ~n_slots/num_layers
    // residents per layer instead of letting a sequential scan evict every
    // layer before it is reused (the 0%-hit LRU thrash on 240 slots / 40
    // layers / top-8).
    int balanced_victim(int layer) {
        int max_count = 0;
        int victim_layer = -1;
        for (int l = 0; l < num_layers_; ++l) {
            const int count = layer_count_[l];
            if (count <= target_per_layer_) continue;
            if (count > max_count) {
                max_count = count;
                victim_layer = l;
            }
        }
        if (victim_layer >= 0) {
            const int s = lru_in_layer(victim_layer);
            if (s >= 0) return s;
        }
        const int s = lru_in_layer(layer);
        if (s >= 0) return s;
        return -1;
    }

    // Replace one victim from the current layer (used when a streamed expert
    // has been requested often enough to replace a stale resident).  Never
    // grows the layer beyond ``target_per_layer`` and never touches a current
    // hit (reserved via ``in_plan_``).
    int force_acquire(int layer) {
        const int s = lru_in_layer(layer);
        if (s >= 0) {
            in_plan_[s] = 1;
            return s;
        }
        return -1;
    }

    int num_layers_;
    int num_experts_;
    int n_slots_;
    int policy_;
    int probation_cap_;
    int protected_cap_;
    bool balanced_;
    int target_per_layer_;
    int n_scratch_;
    int stream_promote_after_;

    std::vector<int8_t> loc_;
    std::vector<int8_t> l2_flag_;
    std::vector<int32_t> slot_of_;
    std::vector<int32_t> stream_seen_;
    int scratch_next_ = 0;

    std::vector<int32_t> slot_layer_;
    std::vector<int32_t> slot_expert_;
    std::vector<int8_t> slot_state_;
    std::vector<int8_t> slot_pinned_;
    std::vector<int32_t> layer_count_;

    std::vector<int8_t> q_of_;
    std::vector<int32_t> q_prev_;
    std::vector<int32_t> q_next_;
    int q_head_[2] = {-1, -1};
    int q_tail_[2] = {-1, -1};
    int q_size_[2] = {0, 0};

    std::vector<int32_t> free_;
    std::vector<int8_t> in_plan_;
    int populated_ = 0;
};

}  // namespace moe_planner
