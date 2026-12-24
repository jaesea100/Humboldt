#include <algorithm>
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
constexpr int max_bound = 511;
using Differences = std::bitset<max_bound + 1>;

// Minimum spans for 1–18 marks, OEIS A003022. Only use these
// lower bounds to prune, never to populate a certificate.
constexpr int min_span[] = {0, 0, 1, 3, 6, 11, 17, 25, 34, 44, 55, 72, 85, 106, 127, 151, 177, 199, 216};

struct Candidate {
    int mark;
    Differences distances;
};

class RulerSearch {
public:
    RulerSearch(int size, int bound, std::uint64_t budget, std::vector<int> required)
        : size_(size), bound_(bound), budget_(budget), required_(std::move(required)) {}

    bool solve() {
        if (size_ >= 13 && size_ <= 18 && bound_ == min_span[size_] && required_.size() > 1) {
            // The bound forces the last mark. Search from the end with the
            // closer mandatory mark first, then reflect the result if needed.
            auto fixed_marks = required_;
            fixed_marks.push_back(bound_);
            std::sort(fixed_marks.begin(), fixed_marks.end());
            fixed_marks.erase(std::unique(fixed_marks.begin(), fixed_marks.end()), fixed_marks.end());
            const bool reverse = fixed_marks[1] > bound_ - fixed_marks[fixed_marks.size() - 2];
            if (reverse) {
                for (int& x : fixed_marks) x = bound_ - x;
                std::reverse(fixed_marks.begin(), fixed_marks.end());
            }
            Differences reserved;
            for (int a : fixed_marks) {
                for (int b : fixed_marks) {
                    if (a <= b) continue;
                    if (reserved[a-b]) return false;
                    reserved.set(a-b);
                }
            }
            std::vector<int> marks{0};
            const auto total = budget_;
            budget_ = (total + 1) / 2;
            bool reflected = reverse;
            if (!span_search(marks, fixed_marks, reserved, {})) {
                budget_ = total;
                for (int& x : fixed_marks) x = bound_ - x;
                std::reverse(fixed_marks.begin(), fixed_marks.end());
                reflected = !reflected;
                if (!span_search(marks, fixed_marks, reserved, {})) return false;
            }
            budget_ = total;
            if (reflected) {
                for (int& x : marks) x = bound_ - x;
                std::reverse(marks.begin(), marks.end());
            }
            solution_ = std::move(marks);
            return true;
        }
        auto endpoint_first = required_;
        endpoint_first.push_back(bound_);
        return try_seed(endpoint_first) || try_seed(required_);
    }

    std::uint64_t nodes() const { return nodes_; }
    const std::vector<int>& solution() const { return solution_; }

private:
    bool span_search(std::vector<int>& marks, const std::vector<int>& mandatory,
                     const Differences& reserved, const Differences& used) {
        if (nodes_ >= budget_) return false;
        ++nodes_;
        const int pos = static_cast<int>(marks.size());
        const int remaining = size_ - pos;
        if (!remaining) return true;
        // Distances to future anchors can be adjacent gaps themselves.
        // Exclude only differences already realized between placed marks.
        Differences realized;
        for (int i = 0; i < pos; ++i)
            for (int j = 0; j < i; ++j) realized.set(marks[i] - marks[j]);
        int min_gap_sum = 0;
        int needed = remaining;
        for (int d = 1; d <= bound_ && needed > 0; ++d) {
            if (!realized[d]) {
                min_gap_sum += d;
                --needed;
            }
        }
        if (min_gap_sum > bound_ - marks.back()) return false;
        int low = marks.back() + 1;
        for (int i = 0; i < pos; ++i) {
            low = std::max(low, marks[i] + min_span[pos-i+1]);
        }
        const auto next = std::upper_bound(mandatory.begin(), mandatory.end(), marks.back());
        if (next == mandatory.end() || mandatory.end() - next > remaining) return false;
        int high = std::min(*next, bound_ - min_span[remaining]);
        if (remaining == 1) low = bound_;
        if (mandatory.end() - next == remaining) low = std::max(low, *next);
        for (int x = low; x <= high && nodes_ < budget_; ++x) {
            const bool fixed = x == *next;
            Differences added;
            bool compatible = true;
            // Required-to-required distances were reserved before the first branch.
            if (!fixed) {
                for (int mark : mandatory) {
                    const int d = std::abs(x - mark);
                    if (reserved[d] || used[d] || added[d]) {
                        compatible = false;
                        break;
                    }
                    added.set(d);
                }
                if (!compatible) continue;
                for (int mark : marks) {
                    if (std::binary_search(mandatory.begin(), mandatory.end(), mark)) continue;
                    const int d = x - mark;
                    if (reserved[d] || used[d] || added[d]) {
                        compatible = false;
                        break;
                    }
                    added.set(d);
                }
            }
            if (!compatible) continue;
            marks.push_back(x);
            if (span_search(marks, mandatory, reserved, used | added)) return true;
            marks.pop_back();
        }
        return false;
    }

    bool try_seed(std::vector<int> fixed) {
        std::sort(fixed.begin(), fixed.end());
        fixed.erase(std::unique(fixed.begin(), fixed.end()), fixed.end());
        if (static_cast<int>(fixed.size()) > size_ || nodes_ >= budget_) return false;
        Differences used;
        for (std::size_t i = 0; i < fixed.size(); ++i) {
            for (std::size_t j = i + 1; j < fixed.size(); ++j) {
                int distance = fixed[j] - fixed[i];
                if (used[distance]) return false;
                used.set(distance);
            }
        }
        std::vector<Candidate> candidates;
        for (int mark = 1; mark <= bound_; ++mark) {
            if (std::binary_search(fixed.begin(), fixed.end(), mark)) continue;
            Differences distances;
            bool compatible = true;
            for (int anchor : fixed) {
                int distance = std::abs(mark - anchor);
                if (used[distance] || distances[distance]) {
                    compatible = false;
                    break;
                }
                distances.set(distance);
            }
            if (compatible) candidates.push_back({mark, distances});
        }
        return dfs(fixed, used, candidates);
    }

    bool dfs(std::vector<int>& selected, const Differences& used,
             const std::vector<Candidate>& candidates) {
        if (nodes_ >= budget_) return false;
        ++nodes_;
        const auto needed = static_cast<std::size_t>(size_) - selected.size();
        if (needed == 0) {
            solution_ = selected;
            std::sort(solution_.begin(), solution_.end());
            return true;
        }
        if (candidates.size() < needed) return false;
        for (std::size_t i = 0; i + needed <= candidates.size() && nodes_ < budget_; ++i) {
            const auto& current = candidates[i];
            const Differences next_used = used | current.distances;
            std::vector<Candidate> next;
            next.reserve(candidates.size() - i - 1);
            for (std::size_t j = i + 1; j < candidates.size() && needed > 1; ++j) {
                const auto& other = candidates[j];
                int distance = other.mark - current.mark;
                if (next_used[distance] || other.distances[distance] ||
                    (next_used & other.distances).any()) continue;
                auto extended = other.distances;
                extended.set(distance);
                next.push_back({other.mark, extended});
            }
            if (next.size() + 1 < needed) continue;
            selected.push_back(current.mark);
            if (dfs(selected, next_used, next)) return true;
            selected.pop_back();
        }
        return false;
    }

    int size_;
    int bound_;
    std::uint64_t budget_;
    std::vector<int> required_;
    std::uint64_t nodes_ = 0;
    std::vector<int> solution_;
};
}

int main() {
    int size, bound, count;
    std::uint64_t budget;
    if (!(std::cin >> size >> bound >> budget >> count) || size < 2 ||
        bound < 1 || bound > max_bound || count < 0 || count > size ||
        budget == 0 || budget > 100000000) return 2;
    std::vector<int> required{0};
    for (int i = 0, mark; i < count; ++i) {
        if (!(std::cin >> mark) || mark < 0 || mark > bound) return 2;
        required.push_back(mark);
    }
    RulerSearch search(size, bound, budget, required);
    bool found = search.solve();
    std::cout << "{\"status\":\"" << (found ? "found" : search.nodes() >= budget ? "budget" : "no_completion")
              << "\",\"nodes\":" << search.nodes() << ",\"answer\":[";
    const auto& answer = search.solution();
    for (std::size_t i = 0; i < answer.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << answer[i];
    }
    std::cout << "]}\n";
}
