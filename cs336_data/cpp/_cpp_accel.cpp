// High-performance C++17 acceleration extension for CS336 Assignment 4 data pipeline.
// Implements:
//   - process_wet_stream: Full Stages 1-5 WET filtering loop (streaming WET framing,
//     URL blocklist, UTF-8/length/ASCII checks, direct fastText C-API calls, C4 line
//     cleaning, Extended Gopher/FineWeb quality filter, domain extraction, JSONL output)
//   - clean_c4_lines: Fast single-pass C4 line boilerplate stripping
//   - gopher_quality_filter: Fast core Gopher filter
//   - extended_quality_filter: Fast single-pass Gopher + C4 + FineWeb filter
//   - normalize_and_minhash: Fast text normalization + rolling 64-bit n-gram hashing +
//     SIMD-friendly multiply-shift MinHash signature for Stage 6
//   - rolling_ngram_hashes_bytes: Fast 64-bit rolling n-gram hashes for decontamination

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Fast ASCII / UTF-8 utilities
// ---------------------------------------------------------------------------

inline unsigned char ascii_lower(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + 32) : c;
}

inline bool is_ascii_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// Returns byte length of Unicode whitespace at s[pos], or 0 if not whitespace.
inline size_t ws_len_at(const char* s, size_t pos, size_t len) noexcept {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        return is_ascii_ws(b0) ? 1 : 0;
    }
    if (b0 == 0xC2 && pos + 1 < len) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        if (b1 == 0xA0 || b1 == 0x85) return 2;
    } else if (b0 == 0xE2 && pos + 2 < len) {
        unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
        unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
        if (b1 == 0x80 && ((b2 >= 0x80 && b2 <= 0x8A) || b2 == 0xA8 || b2 == 0xA9 || b2 == 0xAF)) {
            return 3;
        }
        if (b1 == 0x81 && b2 == 0x9F) return 3;
    } else if (b0 == 0xE3 && pos + 2 < len) {
        if (static_cast<unsigned char>(s[pos + 1]) == 0x80 &&
            static_cast<unsigned char>(s[pos + 2]) == 0x80) {
            return 3;
        }
    }
    return 0;
}

inline bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_alnum_or_underscore(unsigned char c) noexcept {
    return is_ascii_alpha(c) || (c >= '0' && c <= '9') || c == '_';
}

// Decode one UTF-8 codepoint starting at s[pos], advancing pos.
// Returns U+FFFD on invalid byte sequence (matching Python errors="replace").
inline uint32_t decode_utf8(const char* s, size_t len, size_t& pos) noexcept {
    unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0) {
        if (pos + 1 < len) {
            unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            if ((b1 & 0xC0) == 0x80) {
                uint32_t cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F);
                if (cp >= 0x80) {
                    pos += 2;
                    return cp;
                }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (pos + 2 < len) {
            unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                uint32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
                if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
                    pos += 3;
                    return cp;
                }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (pos + 3 < len) {
            unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                uint32_t cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
                              ((b2 & 0x3F) << 6) | (b3 & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    pos += 4;
                    return cp;
                }
            }
        }
        pos += 1;
        return 0xFFFD;
    }
    pos += 1;
    return 0xFFFD;
}

// Fast check for Unicode word character (ASCII alnum/_ plus non-ASCII letters/digits).
// Excludes common non-ASCII punctuation/whitespace/symbols so it closely matches Python \w.
inline bool is_unicode_word_cp(uint32_t cp) noexcept {
    if (cp < 0x80) {
        return is_ascii_alnum_or_underscore(static_cast<unsigned char>(cp));
    }
    if (cp == 0x00A0 || (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x2E00 && cp <= 0x2E7F) ||
        (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65) ||
        (cp >= 0x2190 && cp <= 0x27BF) || (cp >= 0x1F000 && cp <= 0x1FAFF) ||
        cp == 0x00AB || cp == 0x00BB || cp == 0x00B7 || cp == 0x00A9 || cp == 0x00AE ||
        cp == 0x00B0 || cp == 0x00D7 || cp == 0x00F7 || cp == 0xFFFD) {
        return false;
    }
    return true;
}

inline uint64_t fnv1a_64(const char* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Case-insensitive Aho-Corasick automaton (O(n) multi-pattern matching)
// ---------------------------------------------------------------------------

class CaseInsensitiveAC {
public:
    explicit CaseInsensitiveAC(const std::vector<const char*>& patterns) {
        nodes_.push_back(Node{});
        for (const char* pat : patterns) {
            int cur = 0;
            for (const unsigned char* p = reinterpret_cast<const unsigned char*>(pat); *p; ++p) {
                unsigned char c = ascii_lower(*p);
                if (nodes_[cur].next[c] == 0) {
                    int nxt = static_cast<int>(nodes_.size());
                    nodes_[cur].next[c] = nxt;
                    nodes_.push_back(Node{});
                }
                cur = nodes_[cur].next[c];
            }
            nodes_[cur].out = true;
        }
        // Build failure links via BFS
        std::vector<int> q;
        q.reserve(nodes_.size());
        for (int c = 0; c < 128; ++c) {
            int nxt = nodes_[0].next[c];
            if (nxt != 0) {
                nodes_[nxt].fail = 0;
                q.push_back(nxt);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int u = q[qi];
            for (int c = 0; c < 128; ++c) {
                int v = nodes_[u].next[c];
                if (v != 0) {
                    int f = nodes_[u].fail;
                    nodes_[v].fail = nodes_[f].next[c];
                    nodes_[v].out = nodes_[v].out || nodes_[nodes_[v].fail].out;
                    q.push_back(v);
                } else {
                    nodes_[u].next[c] = nodes_[nodes_[u].fail].next[c];
                }
            }
        }
    }

    inline bool matches(const char* s, size_t len) const noexcept {
        int state = 0;
        for (size_t i = 0; i < len; ++i) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 128) {
                state = nodes_[state].next[ascii_lower(c)];
                if (nodes_[state].out) return true;
            } else {
                state = 0;
            }
        }
        return false;
    }

private:
    struct Node {
        int next[128]{};
        int fail = 0;
        bool out = false;
    };
    std::vector<Node> nodes_;
};

const CaseInsensitiveAC& get_url_blocklist_ac() {
    static const CaseInsensitiveAC ac({
        "/wp-login",
        "/wp-admin",
        "/cart",
        "/checkout",
        "/my-account",
        "/login",
        "/signup",
        "/register",
        "porn",
        "xxx",
        "xvideos",
        "xnxx",
        "pornhub",
        "redtube",
        "casino",
        "gambling",
        "bet365",
        "escort",
        "camgirl",
        "hentai",
    });
    return ac;
}

const CaseInsensitiveAC& get_boilerplate_ac() {
    static const CaseInsensitiveAC ac({
        "javascript",
        "lorem ipsum",
        "cookie policy",
        "cookies policy",
        "accept cookies",
        "uses cookies",
        "privacy policy",
        "terms of use",
        "terms of service",
        "all rights reserved",
        "powered by phpbb",
        "powered by wordpress",
        "sign up for our newsletter",
        "subscribe to our newsletter",
        "log in to check your",
        "forgot your password",
        "create an account",
    });
    return ac;
}

// ---------------------------------------------------------------------------
// Terminal punctuation & bullet checks (matching cs336_data/quality.py)
// ---------------------------------------------------------------------------

// Matches regex: [.!?]["'”’)\]]*$
inline bool ends_with_terminal_punct(const char* s, size_t len) noexcept {
    while (len > 0) {
        unsigned char c = static_cast<unsigned char>(s[len - 1]);
        if (c == '"' || c == '\'' || c == ')' || c == ']') {
            len -= 1;
            continue;
        }
        // UTF-8 right double quote ” (E2 80 9D) or right single quote ’ (E2 80 99)
        if (len >= 3 &&
            static_cast<unsigned char>(s[len - 3]) == 0xE2 &&
            static_cast<unsigned char>(s[len - 2]) == 0x80 &&
            (c == 0x9D || c == 0x99)) {
            len -= 3;
            continue;
        }
        return (c == '.' || c == '!' || c == '?');
    }
    return false;
}

inline bool starts_with_bullet(const char* s, size_t len) noexcept {
    if (len == 0) return false;
    unsigned char b0 = static_cast<unsigned char>(s[0]);
    if (b0 == '-' || b0 == '*') return true;
    if (len >= 3) {
        unsigned char b1 = static_cast<unsigned char>(s[1]);
        unsigned char b2 = static_cast<unsigned char>(s[2]);
        // • (E2 80 A2), – (E2 80 93), — (E2 80 94)
        if (b0 == 0xE2 && b1 == 0x80 && (b2 == 0xA2 || b2 == 0x93 || b2 == 0x94)) return true;
        // ● (E2 97 8F), ▪ (E2 96 AA), ▫ (E2 96 AB), ◦ (E2 97 A6)
        if (b0 == 0xE2 && b1 == 0x96 && (b2 == 0xAA || b2 == 0xAB)) return true;
        if (b0 == 0xE2 && b1 == 0x97 && (b2 == 0x8F || b2 == 0xA6)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Stage 3: clean_c4_lines (zero-regex, single-pass C++17)
// ---------------------------------------------------------------------------

void clean_c4_lines_impl(
    const char* data,
    size_t len,
    bool strict_terminal_punct,
    std::string& out
) {
    out.clear();
    if (len == 0) return;
    if (out.capacity() < len) out.reserve(std::min(len, static_cast<size_t>(1 << 20)));

    const auto& bp_ac = get_boilerplate_ac();
    size_t pos = 0;
    bool first_out_line = true;

    while (pos < len) {
        size_t line_start = pos;
        const char* nl = static_cast<const char*>(std::memchr(data + pos, '\n', len - pos));
        size_t line_end = nl ? static_cast<size_t>(nl - data) : len;
        pos = nl ? (line_end + 1) : len;

        if (line_end > line_start && data[line_end - 1] == '\r') {
            line_end -= 1;
        }
        if (line_end <= line_start) continue;

        // Quick scan: count words, locate last word, reject '{' / '}'
        size_t num_words = 0;
        size_t last_w_start = 0, last_w_end = 0;
        bool has_brace = false;

        size_t i = line_start;
        while (i < line_end) {
            size_t wl = 0;
            while (i < line_end && (wl = ws_len_at(data, i, line_end)) > 0) {
                i += wl;
            }
            if (i >= line_end) break;
            size_t ws = i;
            while (i < line_end && ws_len_at(data, i, line_end) == 0) {
                char c = data[i];
                if (c == '{' || c == '}') {
                    has_brace = true;
                    break;
                }
                ++i;
            }
            if (has_brace) break;
            last_w_start = ws;
            last_w_end = i;
            ++num_words;
        }

        if (has_brace || num_words == 0) continue;

        bool has_terminal = ends_with_terminal_punct(data + last_w_start, last_w_end - last_w_start);
        if (strict_terminal_punct) {
            if (!has_terminal || num_words < 3) continue;
        } else {
            if (!has_terminal && num_words < 5) continue;
        }

        if (bp_ac.matches(data + line_start, line_end - line_start)) {
            continue;
        }

        if (!first_out_line) {
            out.push_back('\n');
        }
        first_out_line = false;

        // Emit whitespace-normalized line (" ".join(words))
        size_t j = line_start;
        bool first_word = true;
        while (j < line_end) {
            size_t wl = 0;
            while (j < line_end && (wl = ws_len_at(data, j, line_end)) > 0) j += wl;
            if (j >= line_end) break;
            size_t ws = j;
            while (j < line_end && ws_len_at(data, j, line_end) == 0) ++j;
            if (!first_word) out.push_back(' ');
            first_word = false;
            out.append(data + ws, j - ws);
        }
    }
}

// ---------------------------------------------------------------------------
// Reusable flat hash table for n-gram repetition check (Gopher Appendix A)
// ---------------------------------------------------------------------------

struct NgramEntry {
    uint64_t key = 0;
    uint32_t count = 0;
    uint32_t char_len = 0;
    uint32_t stamp = 0;
};

struct QualityScratch {
    std::vector<uint64_t> word_hashes;
    std::vector<uint32_t> word_lens;
    std::vector<uint64_t> line_hashes;
    std::vector<NgramEntry> table;
    uint32_t stamp = 0;

    double top_ngram_char_fraction(int n, size_t total_word_chars) {
        size_t num_words = word_hashes.size();
        if (num_words < static_cast<size_t>(n) || total_word_chars == 0) return 0.0;

        size_t num_ngrams = num_words - static_cast<size_t>(n) + 1;
        size_t cap = 64;
        while (cap < num_ngrams * 2) cap <<= 1;
        if (table.size() < cap) {
            table.resize(cap);
            stamp = 1;
            for (auto& e : table) e.stamp = 0;
        }
        if (++stamp == 0) {
            stamp = 1;
            for (auto& e : table) e.stamp = 0;
        }
        const size_t mask = cap - 1;
        const uint32_t cur_stamp = stamp;

        uint32_t best_count = 0;
        uint32_t best_chars = 0;

        for (size_t i = 0; i < num_ngrams; ++i) {
            uint64_t key = word_hashes[i];
            uint32_t clen = word_lens[i];
            if (n >= 2) {
                key = key * 0x9E3779B97F4A7C15ULL ^ word_hashes[i + 1];
                clen += word_lens[i + 1];
            }
            if (n >= 3) {
                key = key * 0x9E3779B97F4A7C15ULL ^ word_hashes[i + 2];
                clen += word_lens[i + 2];
            }
            if (n >= 4) {
                key = key * 0x9E3779B97F4A7C15ULL ^ word_hashes[i + 3];
                clen += word_lens[i + 3];
            }
            uint64_t mixed = splitmix64(key);
            if (mixed == 0) mixed = 1;

            size_t slot = static_cast<size_t>(mixed) & mask;
            while (true) {
                NgramEntry& e = table[slot];
                if (e.stamp != cur_stamp) {
                    e.stamp = cur_stamp;
                    e.key = mixed;
                    e.count = 1;
                    e.char_len = clen;
                    if (1 > best_count) {
                        best_count = 1;
                        best_chars = clen;
                    }
                    break;
                }
                if (e.key == mixed) {
                    uint32_t c = ++e.count;
                    if (c > best_count) {
                        best_count = c;
                        best_chars = e.char_len;
                    }
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }

        if (best_count <= 1) return 0.0;
        return static_cast<double>(static_cast<uint64_t>(best_chars) * best_count) /
               static_cast<double>(total_word_chars);
    }
};

inline uint8_t match_english_stopword_bit(const char* w, size_t len) noexcept {
    // {"the", "be", "to", "of", "and", "that", "have", "with"}
    if (len == 2) {
        unsigned char c0 = ascii_lower(static_cast<unsigned char>(w[0]));
        unsigned char c1 = ascii_lower(static_cast<unsigned char>(w[1]));
        if (c0 == 'b' && c1 == 'e') return 1u << 1;
        if (c0 == 't' && c1 == 'o') return 1u << 2;
        if (c0 == 'o' && c1 == 'f') return 1u << 3;
    } else if (len == 3) {
        unsigned char c0 = ascii_lower(static_cast<unsigned char>(w[0]));
        unsigned char c1 = ascii_lower(static_cast<unsigned char>(w[1]));
        unsigned char c2 = ascii_lower(static_cast<unsigned char>(w[2]));
        if (c0 == 't' && c1 == 'h' && c2 == 'e') return 1u << 0;
        if (c0 == 'a' && c1 == 'n' && c2 == 'd') return 1u << 4;
    } else if (len == 4) {
        unsigned char c0 = ascii_lower(static_cast<unsigned char>(w[0]));
        unsigned char c1 = ascii_lower(static_cast<unsigned char>(w[1]));
        unsigned char c2 = ascii_lower(static_cast<unsigned char>(w[2]));
        unsigned char c3 = ascii_lower(static_cast<unsigned char>(w[3]));
        if (c0 == 't' && c1 == 'h' && c2 == 'a' && c3 == 't') return 1u << 5;
        if (c0 == 'h' && c1 == 'a' && c2 == 'v' && c3 == 'e') return 1u << 6;
        if (c0 == 'w' && c1 == 'i' && c2 == 't' && c3 == 'h') return 1u << 7;
    }
    return 0;
}

inline int popcount8(uint8_t x) noexcept {
    return __builtin_popcount(static_cast<unsigned int>(x));
}

// ---------------------------------------------------------------------------
// Stage 4: gopher_quality_filter & extended_quality_filter
// ---------------------------------------------------------------------------

bool gopher_quality_filter_impl(const char* data, size_t len) noexcept {
    if (len == 0) return false;

    // Line-level ellipsis ratio
    size_t raw_lines = 0;
    size_t ellipsis_lines = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t ls = pos;
        const char* nl = static_cast<const char*>(std::memchr(data + pos, '\n', len - pos));
        size_t le = nl ? static_cast<size_t>(nl - data) : len;
        pos = nl ? (le + 1) : len;
        ++raw_lines;
        size_t r = le;
        while (r > ls && is_ascii_ws(static_cast<unsigned char>(data[r - 1]))) --r;
        if (r - ls >= 3 && data[r - 1] == '.' && data[r - 2] == '.' && data[r - 3] == '.') {
            ++ellipsis_lines;
        }
    }
    if (raw_lines > 0 && static_cast<double>(ellipsis_lines) / raw_lines > 0.30) {
        return false;
    }

    // Word scan
    size_t num_words = 0;
    size_t total_word_chars = 0;
    size_t alpha_words = 0;
    size_t i = 0;
    while (i < len) {
        size_t cur = i;
        uint32_t cp = decode_utf8(data, len, i);
        if (!is_unicode_word_cp(cp)) continue;
        size_t wchars = 1;
        bool has_alpha = (cp < 128 && is_ascii_alpha(static_cast<unsigned char>(cp)));
        while (i < len) {
            size_t next_i = i;
            uint32_t ncp = decode_utf8(data, len, next_i);
            if (!is_unicode_word_cp(ncp)) break;
            i = next_i;
            ++wchars;
            if (!has_alpha && ncp < 128 && is_ascii_alpha(static_cast<unsigned char>(ncp))) {
                has_alpha = true;
            }
        }
        (void)cur;
        ++num_words;
        total_word_chars += wchars;
        if (has_alpha) ++alpha_words;
        if (num_words > 100000) return false;
    }

    if (num_words < 50 || num_words > 100000) return false;
    double mean_len = static_cast<double>(total_word_chars) / num_words;
    if (mean_len < 3.0 || mean_len > 10.0) return false;
    if (static_cast<double>(alpha_words) / num_words < 0.80) return false;
    return true;
}

bool extended_quality_filter_impl(
    const char* data,
    size_t len,
    int max_words,
    int min_sentences,
    QualityScratch& scratch
) {
    if (len == 0) return false;

    const size_t effective_max_words =
        static_cast<size_t>(std::min(max_words, 100000));

    // Pass 1: Line statistics + symbol counts
    size_t raw_lines = 0;
    size_t non_empty_lines = 0;
    size_t ellipsis_lines = 0;
    size_t bullet_lines = 0;
    size_t sentence_lines = 0;
    size_t hash_symbols = 0;
    size_t ellipsis_symbols = 0;
    scratch.line_hashes.clear();

    size_t pos = 0;
    while (pos < len) {
        size_t ls = pos;
        const char* nl = static_cast<const char*>(std::memchr(data + pos, '\n', len - pos));
        size_t le = nl ? static_cast<size_t>(nl - data) : len;
        pos = nl ? (le + 1) : len;
        if (le > ls && data[le - 1] == '\r') --le;
        ++raw_lines;

        // Count '#' and non-overlapping "..."
        for (size_t k = ls; k < le; ++k) {
            char c = data[k];
            if (c == '#') {
                ++hash_symbols;
            } else if (c == '.' && k + 2 < le && data[k + 1] == '.' && data[k + 2] == '.') {
                ++ellipsis_symbols;
                k += 2;
            }
        }

        // Trim
        size_t s = ls;
        while (s < le && is_ascii_ws(static_cast<unsigned char>(data[s]))) ++s;
        size_t e = le;
        while (e > s && is_ascii_ws(static_cast<unsigned char>(data[e - 1]))) --e;

        if (e - s >= 3 && data[e - 1] == '.' && data[e - 2] == '.' && data[e - 3] == '.') {
            ++ellipsis_lines;
        }
        if (s >= e) continue;

        ++non_empty_lines;
        if (starts_with_bullet(data + s, e - s)) ++bullet_lines;
        if (ends_with_terminal_punct(data + s, e - s)) ++sentence_lines;
        scratch.line_hashes.push_back(fnv1a_64(data + s, e - s));
    }

    if (raw_lines == 0 || non_empty_lines == 0) return false;
    if (static_cast<double>(ellipsis_lines) / raw_lines > 0.30) return false;
    if (static_cast<double>(bullet_lines) / non_empty_lines > 0.90) return false;

    if (non_empty_lines >= 4) {
        std::sort(scratch.line_hashes.begin(), scratch.line_hashes.end());
        size_t unique_lines = static_cast<size_t>(
            std::unique(scratch.line_hashes.begin(), scratch.line_hashes.end()) -
            scratch.line_hashes.begin()
        );
        if (1.0 - static_cast<double>(unique_lines) / non_empty_lines > 0.30) {
            return false;
        }
    }

    // Sentence count fallback (inline [.!?](?:\s|$))
    if (static_cast<int>(sentence_lines) < min_sentences) {
        size_t inline_sentences = 0;
        for (size_t k = 0; k < len; ++k) {
            char c = data[k];
            if (c == '.' || c == '!' || c == '?') {
                if (k + 1 == len || is_ascii_ws(static_cast<unsigned char>(data[k + 1]))) {
                    ++inline_sentences;
                    if (static_cast<int>(inline_sentences) >= min_sentences) break;
                }
            }
        }
        if (static_cast<int>(std::max(sentence_lines, inline_sentences)) < min_sentences) {
            return false;
        }
    }

    // Pass 2: Word scan, lowercased word hashes, alpha ratio, stopword mask
    scratch.word_hashes.clear();
    scratch.word_lens.clear();
    size_t total_word_chars = 0;
    size_t alpha_words = 0;
    uint8_t stopword_mask = 0;

    size_t i = 0;
    while (i < len) {
        unsigned char b0 = static_cast<unsigned char>(data[i]);
        if (b0 < 0x80) {
            if (!is_ascii_alnum_or_underscore(b0)) {
                ++i;
                continue;
            }
            // Fast ASCII word loop (handles 99%+ of English words without UTF-8 decode)
            size_t ws = i;
            uint64_t wh = 14695981039346656037ULL;
            bool has_alpha = false;
            size_t wchars = 0;
            bool pure_ascii = true;

            while (i < len) {
                unsigned char c = static_cast<unsigned char>(data[i]);
                if (c < 0x80) {
                    if (!is_ascii_alnum_or_underscore(c)) break;
                    if (is_ascii_alpha(c)) has_alpha = true;
                    wh ^= ascii_lower(c);
                    wh *= 1099511628211ULL;
                    ++wchars;
                    ++i;
                } else {
                    pure_ascii = false;
                    size_t next_i = i;
                    uint32_t cp = decode_utf8(data, len, next_i);
                    if (!is_unicode_word_cp(cp)) break;
                    for (size_t b = i; b < next_i; ++b) {
                        wh ^= static_cast<unsigned char>(data[b]);
                        wh *= 1099511628211ULL;
                    }
                    ++wchars;
                    i = next_i;
                }
            }

            if (pure_ascii && wchars >= 2 && wchars <= 4) {
                stopword_mask |= match_english_stopword_bit(data + ws, wchars);
            }
            scratch.word_hashes.push_back(wh);
            scratch.word_lens.push_back(static_cast<uint32_t>(wchars));
            total_word_chars += wchars;
            if (has_alpha) ++alpha_words;
            if (scratch.word_hashes.size() > effective_max_words) return false;
        } else {
            size_t next_i = i;
            uint32_t cp = decode_utf8(data, len, next_i);
            if (!is_unicode_word_cp(cp)) {
                i = next_i;
                continue;
            }
            uint64_t wh = 14695981039346656037ULL;
            for (size_t b = i; b < next_i; ++b) {
                wh ^= static_cast<unsigned char>(data[b]);
                wh *= 1099511628211ULL;
            }
            i = next_i;
            size_t wchars = 1;
            bool has_alpha = false;

            while (i < len) {
                size_t ni = i;
                uint32_t ncp = decode_utf8(data, len, ni);
                if (!is_unicode_word_cp(ncp)) break;
                if (ncp < 0x80) {
                    unsigned char lc = ascii_lower(static_cast<unsigned char>(ncp));
                    if (is_ascii_alpha(lc)) has_alpha = true;
                    wh ^= lc;
                    wh *= 1099511628211ULL;
                } else {
                    for (size_t b = i; b < ni; ++b) {
                        wh ^= static_cast<unsigned char>(data[b]);
                        wh *= 1099511628211ULL;
                    }
                }
                ++wchars;
                i = ni;
            }
            scratch.word_hashes.push_back(wh);
            scratch.word_lens.push_back(static_cast<uint32_t>(wchars));
            total_word_chars += wchars;
            if (has_alpha) ++alpha_words;
            if (scratch.word_hashes.size() > effective_max_words) return false;
        }
    }

    const size_t num_words = scratch.word_hashes.size();
    if (num_words < 50 || num_words > effective_max_words) return false;

    const double mean_word_len = static_cast<double>(total_word_chars) / num_words;
    if (mean_word_len < 3.0 || mean_word_len > 10.0) return false;

    if (static_cast<double>(hash_symbols) / num_words > 0.10 ||
        static_cast<double>(ellipsis_symbols) / num_words > 0.10) {
        return false;
    }

    if (static_cast<double>(alpha_words) / num_words < 0.80) return false;
    if (popcount8(stopword_mask) < 2) return false;

    // Pass 3: Repetition n-gram filters (Gopher Appendix A)
    if (scratch.top_ngram_char_fraction(2, total_word_chars) > 0.20) return false;
    if (scratch.top_ngram_char_fraction(3, total_word_chars) > 0.18) return false;
    if (scratch.top_ngram_char_fraction(4, total_word_chars) > 0.16) return false;

    return true;
}

// ---------------------------------------------------------------------------
// Fast URL domain extraction & JSON serialization
// ---------------------------------------------------------------------------

bool is_common_two_part_tld(std::string_view suffix2) noexcept {
    static const std::unordered_set<std::string_view> kTwoPart = {
        "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk",
        "com.au", "org.au", "net.au", "gov.au", "edu.au",
        "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
        "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
        "com.br", "org.br", "gov.br", "net.br",
        "com.mx", "org.mx", "gob.mx",
        "co.in", "org.in", "net.in", "gov.in", "ac.in",
        "co.nz", "org.nz", "govt.nz",
        "co.za", "org.za", "gov.za",
        "co.kr", "or.kr", "go.kr", "ac.kr",
        "com.tw", "org.tw", "edu.tw", "gov.tw",
        "com.hk", "org.hk", "edu.hk", "gov.hk",
        "com.sg", "org.sg", "edu.sg", "gov.sg",
        "com.tr", "org.tr", "gov.tr",
        "com.ar", "com.pl", "co.il", "co.id", "com.my",
        "com.vn", "com.ua", "com.ru", "com.es", "com.co",
        "com.pe", "com.ph", "com.pk", "com.ng", "com.eg",
        "co.th", "or.th", "ac.th", "com.sa", "com.gr",
    };
    return kTwoPart.find(suffix2) != kTwoPart.end();
}

void extract_domain_fast(std::string_view url, std::string& out) {
    out.clear();
    if (url.empty()) return;

    size_t start = 0;
    size_t scheme = url.find("://");
    if (scheme != std::string_view::npos) {
        start = scheme + 3;
    }
    // Skip optional userinfo@
    size_t end = start;
    while (end < url.size() && url[end] != '/' && url[end] != '?' && url[end] != '#') {
        ++end;
    }
    std::string_view authority = url.substr(start, end - start);
    size_t at_pos = authority.rfind('@');
    if (at_pos != std::string_view::npos) {
        authority = authority.substr(at_pos + 1);
    }
    // Strip port
    if (!authority.empty() && authority.front() != '[') {
        size_t colon = authority.find(':');
        if (colon != std::string_view::npos) {
            authority = authority.substr(0, colon);
        }
    }
    // Trim trailing dots
    while (!authority.empty() && authority.back() == '.') {
        authority.remove_suffix(1);
    }
    if (authority.empty()) return;

    // Lowercase host
    std::string host;
    host.resize(authority.size());
    for (size_t i = 0; i < authority.size(); ++i) {
        host[i] = static_cast<char>(ascii_lower(static_cast<unsigned char>(authority[i])));
    }

    // Find last 3 dots
    size_t dot1 = host.rfind('.');
    if (dot1 == std::string::npos) {
        out = std::move(host);
        return;
    }
    size_t dot2 = (dot1 > 0) ? host.rfind('.', dot1 - 1) : std::string::npos;
    if (dot2 == std::string::npos) {
        out = std::move(host);
        return;
    }
    std::string_view last2(host.data() + dot2 + 1, host.size() - dot2 - 1);
    if (is_common_two_part_tld(last2)) {
        size_t dot3 = (dot2 > 0) ? host.rfind('.', dot2 - 1) : std::string::npos;
        if (dot3 == std::string::npos) {
            out = std::move(host);
        } else {
            out.assign(host.data() + dot3 + 1, host.size() - dot3 - 1);
        }
    } else {
        out.assign(host.data() + dot2 + 1, host.size() - dot2 - 1);
    }
}

void append_json_escaped(std::string& out, const char* s, size_t len) {
    out.push_back('"');
    size_t last = 0;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c == '\\' || c < 0x20) {
            if (i > last) out.append(s + last, i - last);
            switch (c) {
                case '"': out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                case '\b': out.append("\\b"); break;
                case '\f': out.append("\\f"); break;
                default: {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf, 6);
                    break;
                }
            }
            last = i + 1;
        }
    }
    if (len > last) out.append(s + last, len - last);
    out.push_back('"');
}

// Build single-line UTF-8 snippet (max `max_chars` codepoints, whitespace collapsed, ends with '\n')
void build_ft_snippet(const char* data, size_t len, size_t max_chars, std::string& out) {
    out.clear();
    size_t pos = 0;
    size_t chars = 0;
    bool in_ws = true;  // trims leading whitespace
    while (pos < len && chars < max_chars) {
        unsigned char b0 = static_cast<unsigned char>(data[pos]);
        if (b0 < 0x80) {
            ++pos;
            ++chars;
            if (is_ascii_ws(b0)) {
                if (!in_ws) {
                    out.push_back(' ');
                    in_ws = true;
                }
            } else {
                out.push_back(static_cast<char>(b0));
                in_ws = false;
            }
        } else {
            size_t prev = pos;
            uint32_t cp = decode_utf8(data, len, pos);
            ++chars;
            if (cp == 0xFFFD) {
                out.append("\xEF\xBF\xBD", 3);
            } else {
                out.append(data + prev, pos - prev);
            }
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    if (!out.empty()) {
        out.push_back('\n');
    }
}

// Call fasttext_pybind's `predict(snippet_with_nl, 1, 0.0, "replace")` directly via Python C-API.
// Returns false on Python exception.
bool call_fasttext_predict(
    PyObject* predict_fn,
    PyObject* arg_k,
    PyObject* arg_thresh,
    PyObject* arg_err,
    const std::string& snippet,
    std::string& out_label,
    double& out_score
) {
    out_label.clear();
    out_score = 0.0;
    if (snippet.empty()) return true;

    PyObject* py_text = PyUnicode_DecodeUTF8(snippet.data(), static_cast<Py_ssize_t>(snippet.size()), "replace");
    if (!py_text) return false;

    PyObject* res = PyObject_CallFunctionObjArgs(
        predict_fn, py_text, arg_k, arg_thresh, arg_err, nullptr
    );
    Py_DECREF(py_text);
    if (!res) return false;

    if (PyList_Check(res) && PyList_GET_SIZE(res) > 0) {
        PyObject* item = PyList_GET_ITEM(res, 0);
        if (PyTuple_Check(item) && PyTuple_GET_SIZE(item) >= 2) {
            double sc = PyFloat_AsDouble(PyTuple_GET_ITEM(item, 0));
            if (sc < 0.0) sc = 0.0;
            if (sc > 1.0) sc = 1.0;
            Py_ssize_t lbl_len = 0;
            const char* lbl = PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(item, 1), &lbl_len);
            if (lbl) {
                out_label.assign(lbl, static_cast<size_t>(lbl_len));
                out_score = sc;
            }
        }
    }
    Py_DECREF(res);
    return !PyErr_Occurred();
}

// ---------------------------------------------------------------------------
// Streaming WET parser + Stages 1-5 fused loop
// ---------------------------------------------------------------------------

struct StreamReader {
    PyObject* read_fn = nullptr;
    PyObject* chunk_size_obj = nullptr;
    std::string buf;
    size_t pos = 0;
    bool eof = false;

    bool ensure(size_t need) {
        while (buf.size() - pos < need && !eof) {
            if (pos >= (1u << 21)) {  // compact after 2 MiB consumed
                buf.erase(0, pos);
                pos = 0;
            }
            PyObject* chunk = PyObject_CallOneArg(read_fn, chunk_size_obj);
            if (!chunk) return false;
            char* cdata = nullptr;
            Py_ssize_t clen = 0;
            if (PyBytes_AsStringAndSize(chunk, &cdata, &clen) < 0) {
                Py_DECREF(chunk);
                return false;
            }
            if (clen == 0) {
                eof = true;
            } else {
                buf.append(cdata, static_cast<size_t>(clen));
            }
            Py_DECREF(chunk);
        }
        return true;
    }
};

// Parse single-pass UTF-8 stats (char_len, head replacement count, head non-ASCII ratio).
// If invalid UTF-8 bytes exist, writes sanitized UTF-8 into `sanitized` and returns it.
struct Utf8Stats {
    size_t char_len = 0;
    size_t head_chars = 0;
    size_t head_repl = 0;
    size_t head_non_ascii = 0;
    bool had_invalid = false;
};

Utf8Stats inspect_utf8(const char* raw, size_t raw_len, size_t max_chars_limit) noexcept {
    Utf8Stats st{};
    // AVX2/AVX-512 auto-vectorized pure-ASCII fast path
    unsigned char or_all = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        or_all |= static_cast<unsigned char>(raw[i]);
    }
    if ((or_all & 0x80u) == 0) {
        st.char_len = raw_len;
        st.head_chars = std::min(raw_len, static_cast<size_t>(4000));
        return st;
    }

    size_t i = 0;
    while (i < raw_len) {
        unsigned char b0 = static_cast<unsigned char>(raw[i]);
        if (b0 < 0x80) {
            ++i;
            ++st.char_len;
            if (st.head_chars < 4000) ++st.head_chars;
        } else {
            size_t prev = i;
            uint32_t cp = decode_utf8(raw, raw_len, i);
            if (cp == 0xFFFD && (i - prev) == 1) {
                st.had_invalid = true;
            }
            ++st.char_len;
            if (st.head_chars < 4000) {
                ++st.head_chars;
                ++st.head_non_ascii;
                if (cp == 0xFFFD) ++st.head_repl;
            }
        }
        if (st.char_len > max_chars_limit) {
            return st;
        }
    }
    return st;
}

void sanitize_utf8(const char* raw, size_t raw_len, std::string& out) {
    out.clear();
    out.reserve(raw_len + 64);
    size_t i = 0;
    while (i < raw_len) {
        unsigned char b0 = static_cast<unsigned char>(raw[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<char>(b0));
            ++i;
        } else {
            size_t prev = i;
            uint32_t cp = decode_utf8(raw, raw_len, i);
            if (cp == 0xFFFD && (i - prev) == 1) {
                out.append("\xEF\xBF\xBD", 3);
            } else {
                out.append(raw + prev, i - prev);
            }
        }
    }
}

inline bool iequals_prefix(std::string_view line, std::string_view prefix) noexcept {
    if (line.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (ascii_lower(static_cast<unsigned char>(line[i])) !=
            ascii_lower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

inline std::string_view trim_view(std::string_view v) noexcept {
    while (!v.empty() && is_ascii_ws(static_cast<unsigned char>(v.front()))) v.remove_prefix(1);
    while (!v.empty() && is_ascii_ws(static_cast<unsigned char>(v.back()))) v.remove_suffix(1);
    return v;
}

bool flush_output_buffer(PyObject* write_fn, std::string& out_buf) {
    if (out_buf.empty()) return true;
    PyObject* py_bytes = PyBytes_FromStringAndSize(
        out_buf.data(), static_cast<Py_ssize_t>(out_buf.size())
    );
    if (!py_bytes) return false;
    PyObject* res = PyObject_CallOneArg(write_fn, py_bytes);
    Py_DECREF(py_bytes);
    if (!res) return false;
    Py_DECREF(res);
    out_buf.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Stage 6 helpers: normalize_text, rolling 64-bit n-gram hashes, MinHash
// ---------------------------------------------------------------------------

constexpr uint64_t kRollingMult = 0x9E3779B97F4A7C15ULL;

// MurmurHash3_x64_128 (first 64 bits, seed=0) — exact match to mmh3.hash64(word, signed=False)[0]
inline uint64_t rotl64(uint64_t x, int8_t r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t fmix64(uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

uint64_t mmh3_hash64_unsigned(const char* key, size_t len, uint32_t seed = 0) noexcept {
    const uint8_t* data = reinterpret_cast<const uint8_t*>(key);
    const size_t nblocks = len / 16;

    uint64_t h1 = seed;
    uint64_t h2 = seed;

    constexpr uint64_t c1 = 0x87c37b91114253d5ULL;
    constexpr uint64_t c2 = 0x4cf5ad432745937fULL;

    for (size_t i = 0; i < nblocks; ++i) {
        uint64_t k1, k2;
        std::memcpy(&k1, data + i * 16, 8);
        std::memcpy(&k2, data + i * 16 + 8, 8);

        k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = rotl64(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;

        k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = rotl64(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
    }

    const uint8_t* tail = data + nblocks * 16;
    uint64_t k1 = 0;
    uint64_t k2 = 0;

    switch (len & 15) {
        case 15: k2 ^= static_cast<uint64_t>(tail[14]) << 48; [[fallthrough]];
        case 14: k2 ^= static_cast<uint64_t>(tail[13]) << 40; [[fallthrough]];
        case 13: k2 ^= static_cast<uint64_t>(tail[12]) << 32; [[fallthrough]];
        case 12: k2 ^= static_cast<uint64_t>(tail[11]) << 24; [[fallthrough]];
        case 11: k2 ^= static_cast<uint64_t>(tail[10]) << 16; [[fallthrough]];
        case 10: k2 ^= static_cast<uint64_t>(tail[9])  << 8;  [[fallthrough]];
        case 9:  k2 ^= static_cast<uint64_t>(tail[8])  << 0;
                 k2 *= c2; k2 = rotl64(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
        case 8:  k1 ^= static_cast<uint64_t>(tail[7])  << 56; [[fallthrough]];
        case 7:  k1 ^= static_cast<uint64_t>(tail[6])  << 48; [[fallthrough]];
        case 6:  k1 ^= static_cast<uint64_t>(tail[5])  << 40; [[fallthrough]];
        case 5:  k1 ^= static_cast<uint64_t>(tail[4])  << 32; [[fallthrough]];
        case 4:  k1 ^= static_cast<uint64_t>(tail[3])  << 24; [[fallthrough]];
        case 3:  k1 ^= static_cast<uint64_t>(tail[2])  << 16; [[fallthrough]];
        case 2:  k1 ^= static_cast<uint64_t>(tail[1])  << 8;  [[fallthrough]];
        case 1:  k1 ^= static_cast<uint64_t>(tail[0])  << 0;
                 k1 *= c1; k1 = rotl64(k1, 31); k1 *= c2; h1 ^= k1;
    }

    h1 ^= static_cast<uint64_t>(len);
    h2 ^= static_cast<uint64_t>(len);
    h1 += h2;
    h2 += h1;
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 += h2;
    return h1;
}

void compute_rolling_ngrams_from_text(
    const char* data,
    size_t len,
    int n,
    bool allow_short,
    std::vector<uint64_t>& out_hashes
) {
    out_hashes.clear();
    std::vector<uint64_t> wh;
    wh.reserve(len / 5 + 16);

    std::string tok;
    size_t i = 0;
    while (i < len) {
        unsigned char b0 = static_cast<unsigned char>(data[i]);
        if (b0 < 0x80) {
            if (!is_ascii_alnum_or_underscore(b0)) {
                ++i;
                continue;
            }
            tok.clear();
            while (i < len) {
                unsigned char c = static_cast<unsigned char>(data[i]);
                if (c < 0x80) {
                    if (!is_ascii_alnum_or_underscore(c)) break;
                    tok.push_back(static_cast<char>(ascii_lower(c)));
                    ++i;
                } else {
                    size_t ni = i;
                    uint32_t cp = decode_utf8(data, len, ni);
                    if (!is_unicode_word_cp(cp)) break;
                    tok.append(data + i, ni - i);
                    i = ni;
                }
            }
            wh.push_back(mmh3_hash64_unsigned(tok.data(), tok.size()));
        } else {
            size_t ni = i;
            uint32_t cp = decode_utf8(data, len, ni);
            if (!is_unicode_word_cp(cp)) {
                i = ni;
                continue;
            }
            tok.clear();
            tok.append(data + i, ni - i);
            i = ni;
            while (i < len) {
                size_t next_i = i;
                uint32_t ncp = decode_utf8(data, len, next_i);
                if (!is_unicode_word_cp(ncp)) break;
                if (ncp < 0x80) {
                    tok.push_back(static_cast<char>(ascii_lower(static_cast<unsigned char>(ncp))));
                } else {
                    tok.append(data + i, next_i - i);
                }
                i = next_i;
            }
            wh.push_back(mmh3_hash64_unsigned(tok.data(), tok.size()));
        }
    }

    size_t num_tokens = wh.size();
    if (num_tokens == 0) return;
    if (!allow_short && num_tokens < static_cast<size_t>(n)) return;
    size_t eff_n = std::min(static_cast<size_t>(n), num_tokens);
    size_t m = num_tokens - eff_n + 1;
    out_hashes.resize(m);
    for (size_t k = 0; k < m; ++k) {
        uint64_t h = wh[k];
        for (size_t j = 1; j < eff_n; ++j) {
            h = h * kRollingMult + wh[k + j];
        }
        out_hashes[k] = h;
    }
}

// ---------------------------------------------------------------------------
// Python C-API bindings
// ---------------------------------------------------------------------------

PyObject* py_clean_c4_lines(PyObject*, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    int strict = 0;
    if (!PyArg_ParseTuple(args, "s#|p", &data, &len, &strict)) return nullptr;

    std::string out;
    clean_c4_lines_impl(data, static_cast<size_t>(len), strict != 0, out);
    return PyUnicode_FromStringAndSize(out.data(), static_cast<Py_ssize_t>(out.size()));
}

PyObject* py_gopher_quality_filter(PyObject*, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    if (!PyArg_ParseTuple(args, "s#", &data, &len)) return nullptr;
    bool ok = gopher_quality_filter_impl(data, static_cast<size_t>(len));
    return PyBool_FromLong(ok ? 1 : 0);
}

PyObject* py_extended_quality_filter(PyObject*, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    int max_words = 50000;
    int min_sentences = 3;
    if (!PyArg_ParseTuple(args, "s#|ii", &data, &len, &max_words, &min_sentences)) return nullptr;
    static thread_local QualityScratch scratch;
    bool ok = extended_quality_filter_impl(
        data, static_cast<size_t>(len), max_words, min_sentences, scratch
    );
    return PyBool_FromLong(ok ? 1 : 0);
}

PyObject* py_rolling_ngram_hashes_bytes(PyObject*, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    int n = 13;
    if (!PyArg_ParseTuple(args, "s#i", &data, &len, &n)) return nullptr;

    std::vector<uint64_t> hashes;
    compute_rolling_ngrams_from_text(data, static_cast<size_t>(len), n, false, hashes);
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(hashes.data()),
        static_cast<Py_ssize_t>(hashes.size() * sizeof(uint64_t))
    );
}

PyObject* py_minhash_from_text(PyObject*, PyObject* args) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    int n = 5;
    Py_buffer a_buf{}, b_buf{};
    if (!PyArg_ParseTuple(args, "s#iy*y*", &data, &len, &n, &a_buf, &b_buf)) return nullptr;

    if (a_buf.len != b_buf.len || (a_buf.len % 8) != 0) {
        PyBuffer_Release(&a_buf);
        PyBuffer_Release(&b_buf);
        PyErr_SetString(PyExc_ValueError, "a and b must be equal-length uint64 buffers");
        return nullptr;
    }
    const size_t num_hashes = static_cast<size_t>(a_buf.len) / 8;
    const uint64_t* a = static_cast<const uint64_t*>(a_buf.buf);
    const uint64_t* b = static_cast<const uint64_t*>(b_buf.buf);

    std::vector<uint64_t> hashes;
    compute_rolling_ngrams_from_text(data, static_cast<size_t>(len), n, true, hashes);

    std::vector<uint32_t> sig(num_hashes, std::numeric_limits<uint32_t>::max());
    if (!hashes.empty()) {
        std::sort(hashes.begin(), hashes.end());
        hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());

        // Inner loop over hashes vectorizes cleanly with AVX2/AVX-512
        for (size_t h_idx = 0; h_idx < num_hashes; ++h_idx) {
            const uint64_t ai = a[h_idx];
            const uint64_t bi = b[h_idx];
            uint32_t mn = std::numeric_limits<uint32_t>::max();
            for (uint64_t x : hashes) {
                uint32_t v = static_cast<uint32_t>((ai * x + bi) >> 32);
                if (v < mn) mn = v;
            }
            sig[h_idx] = mn;
        }
    }

    PyBuffer_Release(&a_buf);
    PyBuffer_Release(&b_buf);
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(sig.data()),
        static_cast<Py_ssize_t>(sig.size() * sizeof(uint32_t))
    );
}

// process_wet_stream(
//     read_fn, write_fn, lid_predict_fn, nsfw_predict_fn, toxic_predict_fn,
//     min_chars, max_chars, max_non_ascii_ratio, en_threshold, lid_max_chars,
//     strict_c4_lines, max_words, min_sentences, skip_harmful,
//     nsfw_threshold, toxic_threshold, harmful_max_chars
// ) -> dict[str, int]
PyObject* py_process_wet_stream(PyObject*, PyObject* args) {
    PyObject* read_fn = nullptr;
    PyObject* write_fn = nullptr;
    PyObject* lid_predict_fn = nullptr;
    PyObject* nsfw_predict_fn = nullptr;
    PyObject* toxic_predict_fn = nullptr;

    int min_chars = 250;
    int max_chars = 500000;
    double max_non_ascii_ratio = 0.15;
    double en_threshold = 0.80;
    int lid_max_chars = 1200;
    int strict_c4_lines = 0;
    int max_words = 50000;
    int min_sentences = 3;
    int skip_harmful = 0;
    double nsfw_threshold = 0.80;
    double toxic_threshold = 0.80;
    int harmful_max_chars = 2500;

    if (!PyArg_ParseTuple(
            args,
            "OOOOOiiddipiipddi",
            &read_fn,
            &write_fn,
            &lid_predict_fn,
            &nsfw_predict_fn,
            &toxic_predict_fn,
            &min_chars,
            &max_chars,
            &max_non_ascii_ratio,
            &en_threshold,
            &lid_max_chars,
            &strict_c4_lines,
            &max_words,
            &min_sentences,
            &skip_harmful,
            &nsfw_threshold,
            &toxic_threshold,
            &harmful_max_chars
        )) {
        return nullptr;
    }

    PyObject* chunk_size_obj = PyLong_FromLong(4 * 1024 * 1024);
    PyObject* arg_k = PyLong_FromLong(1);
    PyObject* arg_thresh = PyFloat_FromDouble(0.0);
    PyObject* arg_err = PyUnicode_FromString("replace");
    if (!chunk_size_obj || !arg_k || !arg_thresh || !arg_err) {
        Py_XDECREF(chunk_size_obj);
        Py_XDECREF(arg_k);
        Py_XDECREF(arg_thresh);
        Py_XDECREF(arg_err);
        return nullptr;
    }

    StreamReader reader;
    reader.read_fn = read_fn;
    reader.chunk_size_obj = chunk_size_obj;
    reader.buf.reserve(8 * 1024 * 1024);

    const auto& url_ac = get_url_blocklist_ac();
    const size_t max_raw_bytes = static_cast<size_t>(max_chars) * 4;

    QualityScratch scratch;
    std::string sanitized;
    std::string snippet;
    std::string cleaned;
    std::string domain;
    std::string ft_label;
    std::string out_buf;
    out_buf.reserve(4 * 1024 * 1024);

    int64_t total_records = 0;
    int64_t drop_url_blocklist = 0;
    int64_t drop_length_bounds = 0;
    int64_t drop_encoding_noise = 0;
    int64_t drop_non_ascii = 0;
    int64_t drop_non_english = 0;
    int64_t drop_c4_line_clean = 0;
    int64_t drop_quality_heuristics = 0;
    int64_t drop_nsfw = 0;
    int64_t drop_toxic = 0;
    int64_t kept_docs = 0;
    int64_t kept_chars = 0;

    bool ok = true;

    while (true) {
        if (!reader.ensure(64)) {
            ok = false;
            break;
        }
        // Skip inter-record whitespace
        while (reader.pos < reader.buf.size() &&
               (reader.buf[reader.pos] == '\r' || reader.buf[reader.pos] == '\n')) {
            ++reader.pos;
        }
        if (reader.pos >= reader.buf.size()) {
            if (reader.eof) break;
            continue;
        }

        // Locate WARC/ header start
        size_t hdr_start = reader.buf.find("WARC/", reader.pos);
        while (hdr_start == std::string::npos && !reader.eof) {
            // Keep last 4 bytes in case "WARC/" splits across chunk boundary
            if (reader.buf.size() > 4) {
                reader.pos = reader.buf.size() - 4;
            }
            if (!reader.ensure(64 * 1024)) {
                ok = false;
                break;
            }
            hdr_start = reader.buf.find("WARC/", reader.pos);
        }
        if (!ok || hdr_start == std::string::npos) break;
        reader.pos = hdr_start;

        // Locate header end (\r\n\r\n or \n\n) within bounded window (never scan whole 4 MiB buffer!)
        size_t hdr_end = std::string::npos;
        size_t sep_len = 0;
        while (true) {
            size_t avail = reader.buf.size() - reader.pos;
            size_t win_len = std::min(avail, static_cast<size_t>(65536));
            std::string_view win(reader.buf.data() + reader.pos, win_len);
            size_t crlf = win.find("\r\n\r\n");
            size_t lf_limit = (crlf != std::string_view::npos) ? crlf : win_len;
            size_t lf = win.substr(0, lf_limit).find("\n\n");
            if (lf != std::string_view::npos) {
                hdr_end = reader.pos + lf;
                sep_len = 2;
                break;
            }
            if (crlf != std::string_view::npos) {
                hdr_end = reader.pos + crlf;
                sep_len = 4;
                break;
            }
            if (reader.eof || avail >= 65536) break;
            if (!reader.ensure(avail + 64 * 1024)) {
                ok = false;
                break;
            }
        }
        if (!ok || hdr_end == std::string::npos) break;

        // Parse headers
        bool is_conversion = false;
        size_t content_length = 0;
        bool has_content_length = false;
        std::string url;

        size_t hpos = reader.pos;
        while (hpos < hdr_end) {
            size_t nl = reader.buf.find('\n', hpos);
            size_t lend = (nl == std::string::npos || nl > hdr_end) ? hdr_end : nl;
            size_t lclean = (lend > hpos && reader.buf[lend - 1] == '\r') ? (lend - 1) : lend;
            std::string_view hline(reader.buf.data() + hpos, lclean - hpos);

            if (iequals_prefix(hline, "WARC-Type:")) {
                std::string_view val = trim_view(hline.substr(10));
                if (val == "conversion") is_conversion = true;
            } else if (iequals_prefix(hline, "WARC-Target-URI:")) {
                std::string_view val = trim_view(hline.substr(16));
                url.assign(val.data(), val.size());
            } else if (iequals_prefix(hline, "Content-Length:")) {
                std::string_view val = trim_view(hline.substr(15));
                content_length = 0;
                for (char ch : val) {
                    if (ch >= '0' && ch <= '9') {
                        content_length = content_length * 10 + static_cast<size_t>(ch - '0');
                        has_content_length = true;
                    }
                }
            }
            hpos = (nl == std::string::npos || nl >= hdr_end) ? hdr_end : (nl + 1);
        }

        size_t body_start = hdr_end + sep_len;
        reader.pos = body_start;
        if (!has_content_length) continue;

        if (!reader.ensure(content_length)) {
            ok = false;
            break;
        }
        size_t avail = reader.buf.size() - reader.pos;
        size_t body_len = std::min(content_length, avail);
        const char* body_ptr = reader.buf.data() + reader.pos;
        reader.pos += body_len;

        if (!is_conversion) continue;
        ++total_records;

        // Stage 1a: URL blocklist
        if (!url.empty() && url_ac.matches(url.data(), url.size())) {
            ++drop_url_blocklist;
            continue;
        }

        // Stage 1b: Byte & character length bounds + UTF-8/ASCII checks
        if (body_len < static_cast<size_t>(min_chars) || body_len > max_raw_bytes) {
            ++drop_length_bounds;
            continue;
        }

        Utf8Stats ust = inspect_utf8(body_ptr, body_len, static_cast<size_t>(max_chars));
        if (ust.char_len < static_cast<size_t>(min_chars) ||
            ust.char_len > static_cast<size_t>(max_chars)) {
            ++drop_length_bounds;
            continue;
        }
        if (ust.head_repl > 5) {
            ++drop_encoding_noise;
            continue;
        }
        if (ust.head_non_ascii > 0 && ust.head_chars > 0) {
            if (static_cast<double>(ust.head_non_ascii) / ust.head_chars > max_non_ascii_ratio) {
                ++drop_non_ascii;
                continue;
            }
        }

        const char* text_ptr = body_ptr;
        size_t text_len = body_len;
        if (ust.had_invalid) {
            sanitize_utf8(body_ptr, body_len, sanitized);
            text_ptr = sanitized.data();
            text_len = sanitized.size();
        }

        // Stage 2: Language identification (fastText lid.176.bin)
        build_ft_snippet(text_ptr, text_len, static_cast<size_t>(lid_max_chars), snippet);
        double lang_score = 0.0;
        if (snippet.empty()) {
            ++drop_non_english;
            continue;
        }
        if (!call_fasttext_predict(
                lid_predict_fn, arg_k, arg_thresh, arg_err, snippet, ft_label, lang_score)) {
            ok = false;
            break;
        }
        if (ft_label != "__label__en" || lang_score < en_threshold) {
            ++drop_non_english;
            continue;
        }

        // Stage 3: C4-aligned line-level boilerplate stripping
        clean_c4_lines_impl(text_ptr, text_len, strict_c4_lines != 0, cleaned);
        // Count cleaned codepoints if non-ASCII, else bytes == chars
        size_t cleaned_chars = cleaned.size();
        if (cleaned_chars >= static_cast<size_t>(min_chars)) {
            // Only recount UTF-8 codepoints if close to threshold
            if (cleaned_chars < static_cast<size_t>(min_chars) * 4) {
                size_t cp_cnt = 0;
                for (size_t k = 0; k < cleaned.size(); ) {
                    decode_utf8(cleaned.data(), cleaned.size(), k);
                    ++cp_cnt;
                }
                cleaned_chars = cp_cnt;
            }
        }
        if (cleaned_chars < static_cast<size_t>(min_chars)) {
            ++drop_c4_line_clean;
            continue;
        }

        // Stage 4: Extended Gopher + C4 + FineWeb heuristic quality filters
        if (!extended_quality_filter_impl(
                cleaned.data(), cleaned.size(), max_words, min_sentences, scratch)) {
            ++drop_quality_heuristics;
            continue;
        }

        // Stage 5: Harmful content filtering (NSFW + Toxic)
        if (!skip_harmful) {
            build_ft_snippet(
                cleaned.data(), cleaned.size(), static_cast<size_t>(harmful_max_chars), snippet
            );
            if (!snippet.empty()) {
                double nsfw_score = 0.0;
                if (!call_fasttext_predict(
                        nsfw_predict_fn, arg_k, arg_thresh, arg_err, snippet, ft_label, nsfw_score)) {
                    ok = false;
                    break;
                }
                if (ft_label == "__label__nsfw" && nsfw_score >= nsfw_threshold) {
                    ++drop_nsfw;
                    continue;
                }

                double toxic_score = 0.0;
                if (!call_fasttext_predict(
                        toxic_predict_fn, arg_k, arg_thresh, arg_err, snippet, ft_label, toxic_score)) {
                    ok = false;
                    break;
                }
                if (ft_label == "__label__toxic" && toxic_score >= toxic_threshold) {
                    ++drop_toxic;
                    continue;
                }
            }
        }

        // Emit JSONL record
        extract_domain_fast(url, domain);
        out_buf.append("{\"url\": ");
        append_json_escaped(out_buf, url.data(), url.size());
        out_buf.append(", \"domain\": ");
        append_json_escaped(out_buf, domain.data(), domain.size());
        char score_buf[64];
        int slen = std::snprintf(score_buf, sizeof(score_buf), ", \"lang_score\": %.4f, \"text\": ", lang_score);
        out_buf.append(score_buf, static_cast<size_t>(slen));
        append_json_escaped(out_buf, cleaned.data(), cleaned.size());
        out_buf.append("}\n");

        ++kept_docs;
        // Exact codepoint count for stats consistency
        size_t kchars = 0;
        for (size_t k = 0; k < cleaned.size(); ++k) {
            if ((static_cast<unsigned char>(cleaned[k]) & 0xC0) != 0x80) ++kchars;
        }
        kept_chars += static_cast<int64_t>(kchars);

        if (out_buf.size() >= (2u << 20)) {
            if (!flush_output_buffer(write_fn, out_buf)) {
                ok = false;
                break;
            }
        }
    }

    if (ok && !out_buf.empty()) {
        ok = flush_output_buffer(write_fn, out_buf);
    }

    Py_DECREF(chunk_size_obj);
    Py_DECREF(arg_k);
    Py_DECREF(arg_thresh);
    Py_DECREF(arg_err);

    if (!ok) return nullptr;

    PyObject* d = PyDict_New();
    if (!d) return nullptr;
    auto set_i64 = [&](const char* k, int64_t v) {
        if (v == 0 && std::strcmp(k, "total_records") != 0 &&
            std::strcmp(k, "kept_docs") != 0 && std::strcmp(k, "kept_chars") != 0) {
            return;
        }
        PyObject* val = PyLong_FromLongLong(v);
        PyDict_SetItemString(d, k, val);
        Py_DECREF(val);
    };
    set_i64("total_records", total_records);
    set_i64("drop_url_blocklist", drop_url_blocklist);
    set_i64("drop_length_bounds", drop_length_bounds);
    set_i64("drop_encoding_noise", drop_encoding_noise);
    set_i64("drop_non_ascii", drop_non_ascii);
    set_i64("drop_non_english", drop_non_english);
    set_i64("drop_c4_line_clean", drop_c4_line_clean);
    set_i64("drop_quality_heuristics", drop_quality_heuristics);
    set_i64("drop_nsfw", drop_nsfw);
    set_i64("drop_toxic", drop_toxic);
    set_i64("kept_docs", kept_docs);
    set_i64("kept_chars", kept_chars);
    return d;
}

PyMethodDef kMethods[] = {
    {"clean_c4_lines", py_clean_c4_lines, METH_VARARGS,
     "C++17 C4-aligned line-level boilerplate stripping."},
    {"gopher_quality_filter", py_gopher_quality_filter, METH_VARARGS,
     "C++17 core Gopher quality filter."},
    {"extended_quality_filter", py_extended_quality_filter, METH_VARARGS,
     "C++17 extended Gopher + C4 + FineWeb quality filter."},
    {"rolling_ngram_hashes_bytes", py_rolling_ngram_hashes_bytes, METH_VARARGS,
     "C++17 rolling 64-bit word n-gram hashes (returns uint64 bytes)."},
    {"minhash_from_text", py_minhash_from_text, METH_VARARGS,
     "C++17 text normalization + multiply-shift MinHash signature (returns uint32 bytes)."},
    {"process_wet_stream", py_process_wet_stream, METH_VARARGS,
     "C++17 fused Stages 1-5 WET streaming filter."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModuleDef = {
    PyModuleDef_HEAD_INIT,
    "_cpp_accel",
    "C++17 acceleration module for CS336 Assignment 4 data cleaning pipeline.",
    -1,
    kMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__cpp_accel(void) {
    return PyModule_Create(&kModuleDef);
}
