// ============================================================================
//  ChessAI — однофайловый шахматный движок (UCI) на C++17
//  Bitboards, PVS, TT, null-move, LMR, futility, aspiration, PeSTO-оценка.
//  Сборка:  g++ -O3 -std=c++17 -pthread chess_ai.cpp -o chess-ai
//  Режимы:  UCI (для GUI/Lichess-бота), либо введите "play" для игры в консоли.
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

typedef uint64_t U64;
typedef uint16_t Move;
enum { WHITE, BLACK };
enum { P, N, B, R, Q, K };

#define SQ(s) (1ULL << (s))
static inline int popcnt(U64 b) { return __builtin_popcountll(b); }
static inline int lsb(U64 b) { return __builtin_ctzll(b); }
static inline int msb(U64 b) { return 63 - __builtin_clzll(b); }
static inline int pop_lsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }

static const int MATE = 30000, MATE_BOUND = MATE - 200, INF = 32000, MAXPLY = 128, HMAX = 2048;
static const U64 FA = 0x0101010101010101ULL;

// ---------------------------------------------------------------- tables ---
static U64 RAY[8][64], knightAtt[64], kingAtt[64], pawnAtt[2][64], passedMask[2][64];
static U64 zPiece[12][64], zCastle[16], zEp[8], zSide;
static int castleMask[64];
static const int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1}, DR[8] = {1, 1, 0, -1, -1, -1, 0, 1};

static inline U64 rayAtt(int d, int sq, U64 occ) {
    U64 a = RAY[d][sq], blk = a & occ;
    if (blk) a ^= RAY[d][(d <= 2 || d == 7) ? lsb(blk) : msb(blk)];
    return a;
}
static inline U64 bishopAtt(int s, U64 o) { return rayAtt(1, s, o) | rayAtt(3, s, o) | rayAtt(5, s, o) | rayAtt(7, s, o); }
static inline U64 rookAtt(int s, U64 o) { return rayAtt(0, s, o) | rayAtt(2, s, o) | rayAtt(4, s, o) | rayAtt(6, s, o); }

static U64 rngState = 0x9E3779B97F4A7C15ULL;
static U64 rnd() {
    U64 z = (rngState += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void initTables() {
    for (int s = 0; s < 64; s++) {
        int r = s >> 3, f = s & 7;
        for (int d = 0; d < 8; d++) {
            U64 a = 0;
            int rr = r + DR[d], ff = f + DF[d];
            while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) { a |= SQ(rr * 8 + ff); rr += DR[d]; ff += DF[d]; }
            RAY[d][s] = a;
        }
        static const int kn[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
        U64 a = 0, k = 0;
        for (auto &o : kn) { int rr = r + o[0], ff = f + o[1]; if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) a |= SQ(rr * 8 + ff); }
        for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
            if (!dr && !df) continue;
            int rr = r + dr, ff = f + df;
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) k |= SQ(rr * 8 + ff);
        }
        knightAtt[s] = a; kingAtt[s] = k;
        pawnAtt[0][s] = pawnAtt[1][s] = 0;
        for (int df = -1; df <= 1; df += 2) {
            if (f + df < 0 || f + df > 7) continue;
            if (r < 7) pawnAtt[0][s] |= SQ((r + 1) * 8 + f + df);
            if (r > 0) pawnAtt[1][s] |= SQ((r - 1) * 8 + f + df);
        }
        passedMask[0][s] = passedMask[1][s] = 0;
        for (int rr = 0; rr < 8; rr++) for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++) {
            if (rr > r) passedMask[0][s] |= SQ(rr * 8 + ff);
            if (rr < r) passedMask[1][s] |= SQ(rr * 8 + ff);
        }
        castleMask[s] = 15;
    }
    castleMask[0] = 13; castleMask[7] = 14; castleMask[4] = 12;
    castleMask[56] = 7; castleMask[63] = 11; castleMask[60] = 3;
    for (auto &a : zPiece) for (auto &b : a) b = rnd();
    for (auto &a : zCastle) a = rnd();
    for (auto &a : zEp) a = rnd();
    zSide = rnd();
}

// -------------------------------------------------------------- position ---
struct St { U64 key; int8_t cap, castle, ep; int16_t half; };
struct Pos {
    U64 bb[2][6], occ[2], all, key;
    int8_t bd[64];
    int side, castle, ep, half, n;
    St hist[HMAX];

    void clear() {
        memset(bb, 0, sizeof bb); occ[0] = occ[1] = all = key = 0;
        memset(bd, -1, sizeof bd);
        side = WHITE; castle = 0; ep = -1; half = 0; n = 0;
    }
    inline void put(int p, int s) {
        int c = p / 6, t = p % 6;
        bb[c][t] |= SQ(s); occ[c] |= SQ(s); all |= SQ(s); bd[s] = p; key ^= zPiece[p][s];
    }
    inline void del(int s) {
        int p = bd[s], c = p / 6, t = p % 6;
        bb[c][t] ^= SQ(s); occ[c] ^= SQ(s); all ^= SQ(s); bd[s] = -1; key ^= zPiece[p][s];
    }
    inline int kingSq(int c) const { return lsb(bb[c][K]); }
};

static const char *STARTFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static bool setFen(Pos &p, const std::string &fen) {
    p.clear();
    std::istringstream ss(fen);
    std::string brd, stm, cas, eps;
    int hm = 0, fm = 1;
    if (!(ss >> brd >> stm)) return false;
    ss >> cas >> eps >> hm >> fm;
    int r = 7, f = 0;
    for (char ch : brd) {
        if (ch == '/') { r--; f = 0; }
        else if (isdigit((unsigned char)ch)) f += ch - '0';
        else {
            const char *pc = "PNBRQK";
            bool w = isupper((unsigned char)ch);
            const char *x = strchr(pc, toupper(ch));
            if (!x || r < 0 || f > 7) return false;
            p.put((w ? 0 : 6) + (int)(x - pc), r * 8 + f);
            f++;
        }
    }
    if (!p.bb[0][K] || !p.bb[1][K]) return false;
    p.side = stm == "b" ? BLACK : WHITE;
    for (char ch : cas) {
        if (ch == 'K') p.castle |= 1;
        if (ch == 'Q') p.castle |= 2;
        if (ch == 'k') p.castle |= 4;
        if (ch == 'q') p.castle |= 8;
    }
    p.ep = -1;
    if (eps.size() == 2 && eps[0] >= 'a' && eps[0] <= 'h') p.ep = (eps[1] - '1') * 8 + (eps[0] - 'a');
    p.half = hm;
    p.key ^= zCastle[p.castle];
    if (p.ep >= 0) p.key ^= zEp[p.ep & 7];
    if (p.side == BLACK) p.key ^= zSide;
    return true;
}

static inline bool attacked(const Pos &p, int sq, int by) {
    if (pawnAtt[by ^ 1][sq] & p.bb[by][P]) return true;
    if (knightAtt[sq] & p.bb[by][N]) return true;
    if (kingAtt[sq] & p.bb[by][K]) return true;
    if (bishopAtt(sq, p.all) & (p.bb[by][B] | p.bb[by][Q])) return true;
    if (rookAtt(sq, p.all) & (p.bb[by][R] | p.bb[by][Q])) return true;
    return false;
}
static inline bool inCheck(const Pos &p) { return attacked(p, p.kingSq(p.side), p.side ^ 1); }

static void make(Pos &p, Move m) {
    int from = m & 63, to = (m >> 6) & 63, pr = (m >> 12) & 7;
    int pc = p.bd[from], us = p.side, t = pc % 6;
    St &s = p.hist[p.n++];
    s.key = p.key; s.castle = p.castle; s.ep = p.ep; s.half = p.half;
    int cap = p.bd[to], capSq = to;
    if (t == P && p.ep >= 0 && to == p.ep && (from & 7) != (to & 7)) { capSq = us == WHITE ? to - 8 : to + 8; cap = p.bd[capSq]; }
    s.cap = cap;
    if (p.ep >= 0) { p.key ^= zEp[p.ep & 7]; p.ep = -1; }
    p.half++;
    if (cap >= 0) { p.del(capSq); p.half = 0; }
    p.del(from);
    p.put(pr ? us * 6 + pr : pc, to);
    if (t == P) {
        p.half = 0;
        if (abs(to - from) == 16) { p.ep = (from + to) / 2; p.key ^= zEp[p.ep & 7]; }
    }
    if (t == K && abs(to - from) == 2) {
        int rf = to > from ? from + 3 : from - 4, rt = to > from ? from + 1 : from - 1;
        int rp = p.bd[rf]; p.del(rf); p.put(rp, rt);
    }
    p.key ^= zCastle[p.castle];
    p.castle &= castleMask[from] & castleMask[to];
    p.key ^= zCastle[p.castle];
    p.side ^= 1; p.key ^= zSide;
}

static void unmake(Pos &p, Move m) {
    int from = m & 63, to = (m >> 6) & 63, pr = (m >> 12) & 7;
    St &s = p.hist[--p.n];
    p.side ^= 1;
    int us = p.side, pc = p.bd[to];
    int ot = pr ? P : pc % 6;
    p.del(to);
    p.put(pr ? us * 6 + P : pc, from);
    if (s.cap >= 0) {
        int capSq = to;
        if (ot == P && s.ep >= 0 && to == s.ep && (from & 7) != (to & 7)) capSq = us == WHITE ? to - 8 : to + 8;
        p.put(s.cap, capSq);
    }
    if (ot == K && abs(to - from) == 2) {
        int rf = to > from ? from + 3 : from - 4, rt = to > from ? from + 1 : from - 1;
        int rp = p.bd[rt]; p.del(rt); p.put(rp, rf);
    }
    p.castle = s.castle; p.ep = s.ep; p.half = s.half; p.key = s.key;
}

static void makeNull(Pos &p) {
    St &s = p.hist[p.n++];
    s.key = p.key; s.castle = p.castle; s.ep = p.ep; s.half = p.half; s.cap = -1;
    if (p.ep >= 0) { p.key ^= zEp[p.ep & 7]; p.ep = -1; }
    p.half++; p.side ^= 1; p.key ^= zSide;
}
static void unmakeNull(Pos &p) {
    St &s = p.hist[--p.n];
    p.side ^= 1; p.castle = s.castle; p.ep = s.ep; p.half = s.half; p.key = s.key;
}

// ------------------------------------------------------------- movegen -----
struct ML {
    Move m[256]; int s[256]; int n;
    inline void add(int f, int t, int pr = 0) { m[n++] = (Move)(f | (t << 6) | (pr << 12)); }
};

static void genMoves(const Pos &p, ML &l, bool caps) {
    l.n = 0;
    int us = p.side, them = us ^ 1;
    U64 own = p.occ[us], opp = p.occ[them], all = p.all;
    U64 tgt = caps ? opp : ~own;
    int up = us == WHITE ? 8 : -8, promoRank = us == WHITE ? 6 : 1, startRank = us == WHITE ? 1 : 6;
    auto promos = [&](int f, int t) {
        l.add(f, t, Q);
        if (!caps) { l.add(f, t, N); l.add(f, t, R); l.add(f, t, B); }
    };
    U64 pw = p.bb[us][P];
    while (pw) {
        int s = pop_lsb(pw), r = s >> 3, to = s + up;
        if (!(all & SQ(to))) {
            if (r == promoRank) promos(s, to);
            else if (!caps) {
                l.add(s, to);
                if (r == startRank && !(all & SQ(to + up))) l.add(s, to + up);
            }
        }
        U64 a = pawnAtt[us][s] & opp;
        while (a) { int t = pop_lsb(a); if (r == promoRank) promos(s, t); else l.add(s, t); }
        if (p.ep >= 0 && (pawnAtt[us][s] & SQ(p.ep))) l.add(s, p.ep);
    }
    for (int t = N; t <= Q; t++) {
        U64 b = p.bb[us][t];
        while (b) {
            int s = pop_lsb(b);
            U64 a = (t == N ? knightAtt[s] : t == B ? bishopAtt(s, all) : t == R ? rookAtt(s, all) : (bishopAtt(s, all) | rookAtt(s, all))) & tgt;
            while (a) l.add(s, pop_lsb(a));
        }
    }
    int ks = p.kingSq(us);
    U64 a = kingAtt[ks] & tgt;
    while (a) l.add(ks, pop_lsb(a));
    if (!caps) {
        if (us == WHITE) {
            if ((p.castle & 1) && !(all & (SQ(5) | SQ(6))) && !attacked(p, 4, BLACK) && !attacked(p, 5, BLACK) && !attacked(p, 6, BLACK)) l.add(4, 6);
            if ((p.castle & 2) && !(all & (SQ(1) | SQ(2) | SQ(3))) && !attacked(p, 4, BLACK) && !attacked(p, 3, BLACK) && !attacked(p, 2, BLACK)) l.add(4, 2);
        } else {
            if ((p.castle & 4) && !(all & (SQ(61) | SQ(62))) && !attacked(p, 60, WHITE) && !attacked(p, 61, WHITE) && !attacked(p, 62, WHITE)) l.add(60, 62);
            if ((p.castle & 8) && !(all & (SQ(57) | SQ(58) | SQ(59))) && !attacked(p, 60, WHITE) && !attacked(p, 59, WHITE) && !attacked(p, 58, WHITE)) l.add(60, 58);
        }
    }
}

static void legalMoves(Pos &p, ML &out) {
    ML l; genMoves(p, l, false);
    out.n = 0;
    int us = p.side;
    for (int i = 0; i < l.n; i++) {
        make(p, l.m[i]);
        if (!attacked(p, p.kingSq(us), us ^ 1)) out.m[out.n++] = l.m[i];
        unmake(p, l.m[i]);
    }
}

static std::string moveStr(Move m) {
    std::string s;
    s += (char)('a' + (m & 7)); s += (char)('1' + ((m & 63) >> 3));
    int to = (m >> 6) & 63;
    s += (char)('a' + (to & 7)); s += (char)('1' + (to >> 3));
    int pr = (m >> 12) & 7;
    if (pr) s += "?nbrq"[pr];
    return s;
}
static Move parseMove(Pos &p, const std::string &str) {
    ML l; legalMoves(p, l);
    for (int i = 0; i < l.n; i++) if (moveStr(l.m[i]) == str) return l.m[i];
    return 0;
}

static U64 perft(Pos &p, int d) {
    if (d == 0) return 1;
    ML l; legalMoves(p, l);
    if (d == 1) return l.n;
    U64 c = 0;
    for (int i = 0; i < l.n; i++) { make(p, l.m[i]); c += perft(p, d - 1); unmake(p, l.m[i]); }
    return c;
}

// ---------------------------------------------------------------- eval -----
static const int MGV[6] = {82, 337, 365, 477, 1025, 0}, EGV[6] = {94, 281, 297, 512, 936, 0}, PHW[6] = {0, 1, 1, 2, 4, 0};
// PeSTO tables, a8..h1 порядок (вид со стороны белых)
static const int MGT[6][64] = {
{0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23, -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0},
{-167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44, -9,17,19,53,37,69,18,22, -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16, -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23},
{-29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2, -4,5,19,50,37,37,7,-2, -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10, 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21},
{32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16, -24,-11,7,26,24,35,-8,-20, -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33, -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26},
{-28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57, -27,-27,-16,-16,-1,17,-2,1, -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5, -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50},
{-65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22, -17,-20,-12,-27,-30,-25,-14,-36, -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27, 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,8,-28,24,14}};
static const int EGT[6][64] = {
{0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17, 13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0},
{-58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41, -17,3,22,22,22,11,8,-18, -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22, -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64},
{-14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4, -3,9,12,9,14,10,3,2, -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15, -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17},
{13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2, 3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20},
{-9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9, 3,22,24,45,57,40,57,36, -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5, -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41},
{-74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13, -8,22,24,27,26,33,26,3, -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9, -27,-11,4,13,14,4,-5,-17, -53,-34,-21,-11,-28,-14,-24,-43}};

static int evaluate(const Pos &p) {
    int mg[2] = {0, 0}, eg[2] = {0, 0}, phase = 0;
    static const int passBonus[8] = {0, 5, 10, 20, 35, 60, 100, 0};
    for (int c = 0; c < 2; c++) {
        U64 own = p.occ[c], ownP = p.bb[c][P], oppP = p.bb[c ^ 1][P];
        for (int t = 0; t < 6; t++) {
            U64 b = p.bb[c][t];
            while (b) {
                int s = pop_lsb(b), idx = c == WHITE ? s ^ 56 : s;
                mg[c] += MGV[t] + MGT[t][idx]; eg[c] += EGV[t] + EGT[t][idx];
                phase += PHW[t];
                int f = s & 7;
                if (t == P) {
                    int rk = c == WHITE ? s >> 3 : 7 - (s >> 3);
                    if (!(passedMask[c][s] & oppP)) { mg[c] += passBonus[rk] / 2; eg[c] += passBonus[rk]; }
                    U64 adj = (f > 0 ? FA << (f - 1) : 0) | (f < 7 ? FA << (f + 1) : 0);
                    if (!(ownP & adj)) { mg[c] -= 10; eg[c] -= 12; }
                } else if (t == N) {
                    int m = popcnt(knightAtt[s] & ~own) - 4; mg[c] += m * 4; eg[c] += m * 4;
                } else if (t == B) {
                    int m = popcnt(bishopAtt(s, p.all) & ~own) - 6; mg[c] += m * 5; eg[c] += m * 5;
                } else if (t == R) {
                    int m = popcnt(rookAtt(s, p.all) & ~own) - 7; mg[c] += m * 2; eg[c] += m * 4;
                    U64 fm = FA << f;
                    if (!(ownP & fm)) { int v = (oppP & fm) ? 8 : 15; mg[c] += v; eg[c] += v / 2; }
                } else if (t == Q) {
                    int m = popcnt((bishopAtt(s, p.all) | rookAtt(s, p.all)) & ~own) - 14; mg[c] += m; eg[c] += m * 2;
                }
            }
        }
        for (int f = 0; f < 8; f++) {
            int cnt = popcnt(ownP & (FA << f));
            if (cnt > 1) { mg[c] -= (cnt - 1) * 10; eg[c] -= (cnt - 1) * 15; }
        }
        if (popcnt(p.bb[c][B]) >= 2) { mg[c] += 30; eg[c] += 50; }
        // пешечный щит короля
        U64 k = SQ(p.kingSq(c)), sh;
        U64 notA = ~FA, notH = ~(FA << 7);
        if (c == WHITE) { sh = (k << 8) | ((k << 7) & notH) | ((k << 9) & notA); sh |= sh << 8; }
        else { sh = (k >> 8) | ((k >> 7) & notA) | ((k >> 9) & notH); sh |= sh >> 8; }
        mg[c] += popcnt(sh & ownP) * 9;
    }
    if (phase > 24) phase = 24;
    int smg = mg[0] - mg[1], seg = eg[0] - eg[1];
    int sc = (smg * phase + seg * (24 - phase)) / 24;
    return (p.side == WHITE ? sc : -sc) + 10;
}

// -------------------------------------------------------------- search -----
struct TTE { U64 key; Move mv; int16_t sc; int8_t d; uint8_t fl; };
static std::vector<TTE> TT;
static U64 ttMask = 0;
static void ttResize(int mb) {
    size_t n = (size_t)mb * 1024 * 1024 / sizeof(TTE), pw = 1;
    while (pw * 2 <= n) pw *= 2;
    TT.assign(pw, TTE{0, 0, 0, 0, 0}); ttMask = pw - 1;
}

static std::atomic<bool> stopFlag(false);
static U64 nodes, maxNodes;
static long long t0, softMs, hardMs;
static int maxDepth;
static bool canStop, verbose = true;
static Move killers[MAXPLY + 2][2], pvTab[MAXPLY + 2][MAXPLY + 2];
static int pvLen[MAXPLY + 2], histTab[2][64][64], lmrTab[64][64];

static long long nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static const int PV_[6] = {100, 320, 330, 500, 900, 20000};

// Static Exchange Evaluation: выгоден ли размен на поле "to" не хуже порога thr
static const int SEEV[6] = {100, 320, 330, 500, 900, 0};
static inline U64 attackersTo(const Pos &p, int sq, U64 occ) {
    return (pawnAtt[1][sq] & p.bb[0][P]) | (pawnAtt[0][sq] & p.bb[1][P]) |
           (knightAtt[sq] & (p.bb[0][N] | p.bb[1][N])) | (kingAtt[sq] & (p.bb[0][K] | p.bb[1][K])) |
           (bishopAtt(sq, occ) & (p.bb[0][B] | p.bb[1][B] | p.bb[0][Q] | p.bb[1][Q])) |
           (rookAtt(sq, occ) & (p.bb[0][R] | p.bb[1][R] | p.bb[0][Q] | p.bb[1][Q]));
}
static bool seeGE(const Pos &p, Move m, int thr) {
    int from = m & 63, to = (m >> 6) & 63, at = p.bd[from] % 6;
    U64 occ = p.all ^ SQ(from) ^ SQ(to);
    int vt = -1;
    if (p.bd[to] >= 0) vt = p.bd[to] % 6;
    else if (at == P && p.ep == to && (from & 7) != (to & 7)) { vt = P; occ ^= SQ(p.side == WHITE ? to - 8 : to + 8); }
    int swap = (vt >= 0 ? SEEV[vt] : 0) - thr;
    if (swap < 0) return false;
    swap = SEEV[at] - swap;
    if (swap <= 0) return true;
    U64 att = attackersTo(p, to, occ) & occ;
    U64 bq = p.bb[0][B] | p.bb[1][B] | p.bb[0][Q] | p.bb[1][Q], rq = p.bb[0][R] | p.bb[1][R] | p.bb[0][Q] | p.bb[1][Q];
    int stm = p.side, res = 1;
    while (true) {
        stm ^= 1; att &= occ;
        U64 mine = att & p.occ[stm];
        if (!mine) break;
        res ^= 1;
        int t = P; U64 b = 0;
        for (; t <= K; t++) { b = mine & p.bb[stm][t]; if (b) break; }
        if (t == K) return (att & p.occ[stm ^ 1]) ? (res ^ 1) : res;
        swap = SEEV[t] - swap;
        if (swap < res) break;
        occ ^= b & -b;
        att |= (bishopAtt(to, occ) & bq) | (rookAtt(to, occ) & rq);
    }
    return res != 0;
}

static bool isDraw(const Pos &p) {
    if (p.half >= 100) return true;
    for (int i = p.n - 2; i >= 0 && i >= p.n - p.half; i -= 2) if (p.hist[i].key == p.key) return true;
    if (!p.bb[0][P] && !p.bb[1][P] && !p.bb[0][R] && !p.bb[1][R] && !p.bb[0][Q] && !p.bb[1][Q] && popcnt(p.all) <= 3) return true;
    return false;
}

static void scoreMoves(const Pos &p, ML &l, Move ttm, int ply) {
    for (int i = 0; i < l.n; i++) {
        Move m = l.m[i];
        int from = m & 63, to = (m >> 6) & 63, pr = (m >> 12) & 7, at = p.bd[from] % 6;
        int vt = p.bd[to] >= 0 ? p.bd[to] % 6 : ((at == P && p.ep == to && (from & 7) != (to & 7)) ? P : -1);
        int sc;
        if (m == ttm) sc = 10000000;
        else if (vt >= 0) sc = (seeGE(p, m, 0) ? 500000 : -100000) + vt * 100 - at + (pr ? 5000 : 0);
        else if (pr) sc = 450000 + pr;
        else if (m == killers[ply][0]) sc = 400000;
        else if (m == killers[ply][1]) sc = 390000;
        else sc = histTab[p.side][from][to];
        l.s[i] = sc;
    }
}
static inline void pickMove(ML &l, int i) {
    int b = i;
    for (int j = i + 1; j < l.n; j++) if (l.s[j] > l.s[b]) b = j;
    std::swap(l.m[i], l.m[b]); std::swap(l.s[i], l.s[b]);
}
static void histUpdate(int c, Move m, int bonus) {
    int &h = histTab[c][m & 63][(m >> 6) & 63];
    bonus = std::max(-16000, std::min(16000, bonus));
    h += bonus - h * abs(bonus) / 16384;
}
static inline void checkTime() {
    if (!canStop) return;
    if (stopFlag.load(std::memory_order_relaxed)) return;
    if ((hardMs > 0 && nowMs() - t0 >= hardMs) || (maxNodes && nodes >= maxNodes)) stopFlag = true;
}

static int qsearch(Pos &p, int alpha, int beta, int ply) {
    nodes++;
    if (!(nodes & 2047)) checkTime();
    if (stopFlag.load(std::memory_order_relaxed)) return 0;
    if (ply >= MAXPLY) return evaluate(p);
    bool chk = inCheck(p);
    int stand = -INF, best = -INF;
    if (!chk) {
        stand = best = evaluate(p);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
    }
    ML l; genMoves(p, l, !chk);
    scoreMoves(p, l, 0, ply);
    int us = p.side, legal = 0;
    for (int i = 0; i < l.n; i++) {
        pickMove(l, i);
        Move m = l.m[i];
        if (!chk) {
            int to = (m >> 6) & 63, vt = p.bd[to] >= 0 ? p.bd[to] % 6 : P;
            if (!((m >> 12) & 7) && stand + PV_[vt] + 200 < alpha) continue;
            if (!((m >> 12) & 7) && !seeGE(p, m, 0)) continue;
        }
        make(p, m);
        if (attacked(p, p.kingSq(us), us ^ 1)) { unmake(p, m); continue; }
        legal++;
        int sc = -qsearch(p, -beta, -alpha, ply + 1);
        unmake(p, m);
        if (stopFlag.load(std::memory_order_relaxed)) return 0;
        if (sc > best) { best = sc; if (sc > alpha) { alpha = sc; if (sc >= beta) break; } }
    }
    if (chk && !legal) return -MATE + ply;
    return best;
}

static int negamax(Pos &p, int depth, int alpha, int beta, int ply, bool nullOk) {
    pvLen[ply] = ply;
    if (stopFlag.load(std::memory_order_relaxed)) return 0;
    bool pvNode = beta - alpha > 1, chk = inCheck(p);
    if (ply > 0) {
        if (isDraw(p)) return 0;
        if (ply >= MAXPLY) return evaluate(p);
        alpha = std::max(alpha, -MATE + ply); beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }
    if (chk) depth++;
    if (depth <= 0) return qsearch(p, alpha, beta, ply);
    nodes++;
    if (!(nodes & 2047)) checkTime();

    Move ttm = 0;
    TTE &e = TT[p.key & ttMask];
    if (e.key == p.key) {
        ttm = e.mv;
        if (ply > 0 && !pvNode && e.d >= depth) {
            int sc = e.sc;
            if (sc > MATE_BOUND) sc -= ply; else if (sc < -MATE_BOUND) sc += ply;
            if (e.fl == 3 || (e.fl == 1 && sc >= beta) || (e.fl == 2 && sc <= alpha)) return sc;
        }
    }
    int us = p.side;
    int se = chk ? -INF : evaluate(p);
    if (!pvNode && !chk) {
        if (depth <= 6 && se - 90 * depth >= beta && beta > -MATE_BOUND) return se;
        if (nullOk && depth >= 3 && se >= beta && (p.occ[us] & ~(p.bb[us][P] | p.bb[us][K]))) {
            int R_ = 3 + depth / 4 + std::min(2, (se - beta) / 200);
            makeNull(p);
            int sc = -negamax(p, depth - 1 - R_, -beta, -beta + 1, ply + 1, false);
            unmakeNull(p);
            if (stopFlag.load(std::memory_order_relaxed)) return 0;
            if (sc >= beta) return sc > MATE_BOUND ? beta : sc;
        }
    }
    ML l; genMoves(p, l, false);
    scoreMoves(p, l, ttm, ply);
    int best = -INF, origAlpha = alpha, legal = 0;
    Move bestMove = 0, quiets[64]; int nq = 0;
    for (int i = 0; i < l.n; i++) {
        pickMove(l, i);
        Move m = l.m[i];
        int to = (m >> 6) & 63, from = m & 63, pr = (m >> 12) & 7;
        bool capt = p.bd[to] >= 0 || (p.bd[from] % 6 == P && to == p.ep && (from & 7) != (to & 7));
        bool quiet = !capt && !pr;
        if (!pvNode && !chk && quiet && best > -MATE_BOUND && depth <= 4 && legal > 3 + depth * depth) continue;
        if (!pvNode && !chk && !pr && depth <= 5 && legal > 0 && best > -MATE_BOUND &&
            !seeGE(p, m, capt ? -100 * depth : -60 * depth * depth)) continue;
        make(p, m);
        if (attacked(p, p.kingSq(us), us ^ 1)) { unmake(p, m); continue; }
        legal++;
        bool gc = inCheck(p);
        if (!pvNode && !chk && quiet && !gc && depth <= 3 && legal > 1 && best > -MATE_BOUND && se + 120 * depth <= alpha) { unmake(p, m); continue; }
        int nd = depth - 1, sc;
        if (legal == 1) sc = -negamax(p, nd, -beta, -alpha, ply + 1, true);
        else {
            int r = 0;
            if (depth >= 3 && legal >= 4 && quiet && !chk) {
                r = lmrTab[std::min(depth, 63)][std::min(legal, 63)];
                if (pvNode) r--;
                if (gc) r--;
                r = std::max(0, std::min(r, nd - 1));
            }
            sc = -negamax(p, nd - r, -alpha - 1, -alpha, ply + 1, true);
            if (sc > alpha && r > 0) sc = -negamax(p, nd, -alpha - 1, -alpha, ply + 1, true);
            if (sc > alpha && sc < beta) sc = -negamax(p, nd, -beta, -alpha, ply + 1, true);
        }
        unmake(p, m);
        if (stopFlag.load(std::memory_order_relaxed)) return 0;
        if (quiet && nq < 64) quiets[nq++] = m;
        if (sc > best) {
            best = sc; bestMove = m;
            if (sc > alpha) {
                alpha = sc;
                pvTab[ply][ply] = m;
                for (int j = ply + 1; j < pvLen[ply + 1]; j++) pvTab[ply][j] = pvTab[ply + 1][j];
                pvLen[ply] = std::max(ply + 1, pvLen[ply + 1]);
                if (sc >= beta) {
                    if (quiet) {
                        if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                        int b = depth * depth;
                        histUpdate(us, m, b);
                        for (int j = 0; j < nq - 1; j++) histUpdate(us, quiets[j], -b);
                    }
                    break;
                }
            }
        }
    }
    if (!legal) return chk ? -MATE + ply : 0;
    int store = best;
    if (store > MATE_BOUND) store += ply; else if (store < -MATE_BOUND) store -= ply;
    if (e.key != p.key || depth + 2 >= e.d) {
        e.key = p.key; e.d = (int8_t)depth; e.sc = (int16_t)store;
        e.fl = best >= beta ? 1 : (best > origAlpha ? 3 : 2);
        if (bestMove) e.mv = bestMove; else if (e.key != p.key) e.mv = 0;
    }
    return best;
}

struct Limits { long long movetime = 0, wtime = -1, btime = -1, winc = 0, binc = 0; int movestogo = 0, depth = 0, mate = 0; U64 nodes = 0; bool infinite = false; };
static int gScore = 0;

static Move think(Pos &root, const Limits &lim) {
    nodes = 0; t0 = nowMs(); maxNodes = lim.nodes; canStop = false;
    maxDepth = lim.depth ? std::min(lim.depth, MAXPLY - 1) : MAXPLY - 1;
    if (lim.mate) maxDepth = std::min(MAXPLY - 1, lim.mate * 2 + 2);
    softMs = hardMs = 0;
    if (lim.movetime) { softMs = lim.movetime; hardMs = std::max(1LL, lim.movetime - 5); }
    else if (!lim.infinite && !lim.depth && !lim.nodes && !lim.mate) {
        long long T = root.side == WHITE ? lim.wtime : lim.btime, I = root.side == WHITE ? lim.winc : lim.binc;
        if (T >= 0) {
            int mtg = lim.movestogo > 0 ? std::min(lim.movestogo, 40) : 28;
            softMs = T / mtg + I * 3 / 4;
            softMs = std::min(softMs, T * 2 / 5);
            hardMs = std::min(T - 30, softMs * 4);
            if (hardMs < 5) hardMs = 5;
            if (softMs > hardMs) softMs = hardMs;
        }
    }
    memset(killers, 0, sizeof killers);
    for (auto &a : histTab) for (auto &b : a) for (auto &c : b) c /= 2;
    ML legal; legalMoves(root, legal);
    if (!legal.n) return 0;
    Move best = legal.m[0];
    int score = 0;
    for (int d = 1; d <= maxDepth; d++) {
        int alpha = -INF, beta = INF, delta = 25;
        if (d >= 5) { alpha = std::max(-INF, score - delta); beta = std::min(INF, score + delta); }
        canStop = d > 1;
        int sc;
        while (true) {
            sc = negamax(root, d, alpha, beta, 0, false);
            if (stopFlag) break;
            if (sc <= alpha) { beta = (alpha + beta) / 2; alpha = std::max(-INF, sc - delta); }
            else if (sc >= beta) beta = std::min(INF, sc + delta);
            else break;
            delta += delta / 2;
            if (delta > 800) { alpha = -INF; beta = INF; }
        }
        if (stopFlag) break;
        score = sc; gScore = sc;
        if (pvLen[0] > 0) best = pvTab[0][0];
        if (verbose) {
            long long el = nowMs() - t0;
            printf("info depth %d score ", d);
            if (abs(score) > MATE_BOUND) printf("mate %d", (score > 0 ? 1 : -1) * ((MATE - abs(score) + 1) / 2));
            else printf("cp %d", score);
            printf(" nodes %llu nps %llu time %lld pv", (unsigned long long)nodes, (unsigned long long)(nodes * 1000 / (el + 1)), el);
            for (int i = 0; i < pvLen[0]; i++) printf(" %s", moveStr(pvTab[0][i]).c_str());
            printf("\n"); fflush(stdout);
        }
        if (softMs && (nowMs() - t0) * 2 > softMs) break;
        // мат доказан: глубина поиска покрывает его длину
        if (abs(score) > MATE_BOUND && MATE - abs(score) <= d && !lim.infinite) break;
    }
    return best;
}

// ----------------------------------------------------------------- UCI -----
static Pos *gPos = nullptr;
static std::thread worker;

static void stopSearch() {
    stopFlag = true;
    if (worker.joinable()) worker.join();
}

static void printBoard(const Pos &p) {
    for (int r = 7; r >= 0; r--) {
        printf(" %d ", r + 1);
        for (int f = 0; f < 8; f++) printf(" %c", p.bd[r * 8 + f] < 0 ? '.' : "PNBRQKpnbrqk"[(int)p.bd[r * 8 + f]]);
        printf("\n");
    }
    printf("\n    a b c d e f g h\n");
}

static bool askYes(const char *q) {
    printf("%s (д/н): ", q); fflush(stdout);
    std::string a;
    if (!std::getline(std::cin, a)) return false;
    return a == "д" || a == "да" || a == "y" || a == "yes" || a == "Д" || a == "Да";
}
static std::string scoreStr(int sc) {
    char buf[64];
    if (abs(sc) > MATE_BOUND) snprintf(buf, sizeof buf, "мат в %d", (MATE - abs(sc) + 1) / 2);
    else snprintf(buf, sizeof buf, "%+.2f", sc / 100.0);
    return buf;
}
static Move quickThink(Pos &p, int ms, int *sc) {
    Limits lim; lim.movetime = ms; stopFlag = false;
    Move m = think(p, lim);
    if (sc) *sc = gScore;
    return m;
}

static void playConsole(Pos &p) {
    setFen(p, STARTFEN);
    verbose = false;
    bool warn = true;
    int humanSide = WHITE;
    std::vector<Move> played;
    printf("=== ChessAI: игра в консоли ===\n"
           "Ходы: e2e4 (e7e8q — превращение). Команды: hint, undo, eval, warn on|off, draw, resign, quit.\n"
           "Движок предупредит, если ваш ход — грубая ошибка или пропускает/допускает быстрый мат.\n");
    std::string line;
    while (true) {
        printBoard(p);
        ML l; legalMoves(p, l);
        if (!l.n) {
            if (inCheck(p)) printf("Мат! Победили %s.\n", p.side == WHITE ? "чёрные" : "белые");
            else printf("Пат — ничья.\n");
            if (askYes("Сыграть ещё одну партию?")) { setFen(p, STARTFEN); played.clear(); continue; }
            break;
        }
        if (isDraw(p)) { printf("Ничья (повтор/правило 50 ходов/материал).\n"); break; }
        if (inCheck(p)) printf("Шах!\n");
        if (p.side == humanSide) {
            printf("Ваш ход: "); fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "quit" || line == "exit" || line == "выход") {
                if (askYes("Вы точно хотите завершить партию?")) break;
                continue;
            }
            if (line == "resign" || line == "сдаюсь") {
                if (askYes("Вы точно хотите сдаться?")) { printf("Вы сдались. Победа движка.\n"); break; }
                continue;
            }
            if (line == "draw" || line == "ничья") {
                if (!askYes("Вы точно хотите предложить ничью?")) continue;
                int sc; quickThink(p, 500, &sc);
                if (sc <= 0) { printf("Движок принимает ничью.\n"); break; }
                printf("Движок отклоняет ничью (оценка %s в его пользу).\n", scoreStr(sc).c_str());
                continue;
            }
            if (line == "warn on") { warn = true; printf("Предупреждения включены.\n"); continue; }
            if (line == "warn off") { warn = false; printf("Предупреждения выключены.\n"); continue; }
            if (line == "eval") { printf("Статическая оценка: %d cp\n", evaluate(p)); continue; }
            if (line == "undo") {
                if (played.size() < 2) { printf("Нечего отменять.\n"); continue; }
                unmake(p, played.back()); played.pop_back();
                unmake(p, played.back()); played.pop_back();
                continue;
            }
            if (line == "hint") {
                int sc; Move h = quickThink(p, 1500, &sc);
                printf("Подсказка: %s (оценка %s)\n", moveStr(h).c_str(), scoreStr(sc).c_str());
                continue;
            }
            Move m = parseMove(p, line);
            if (!m) { printf("Нелегальный ход или неизвестная команда.\n"); continue; }
            if (warn) {
                int sBest; Move best = quickThink(p, 400, &sBest);
                make(p, m);
                ML l2; legalMoves(p, l2);
                if (l2.n) {
                    int sAfter; quickThink(p, 400, &sAfter);
                    int mine = -sAfter;
                    std::string msg;
                    if (mine < -MATE_BOUND) msg = "после этого хода вам грозит мат (" + scoreStr(sAfter) + " у соперника)!";
                    else if (m != best && sBest > MATE_BOUND && mine < MATE_BOUND) msg = "вы пропускаете " + scoreStr(sBest) + ". Лучше " + moveStr(best) + ".";
                    else if (m != best && sBest - mine >= 200) msg = "ход заметно слабее: оценка " + scoreStr(sBest) + " → " + scoreStr(mine) + ". Лучше " + moveStr(best) + ".";
                    if (!msg.empty()) {
                        printf("⚠ Осторожно: %s\n", msg.c_str());
                        if (!askYes("Вы точно хотите так сходить?")) { unmake(p, m); continue; }
                    }
                }
            } else make(p, m);
            played.push_back(m);
        } else {
            int sc; Move m = quickThink(p, 1500, &sc);
            printf("Движок: %s", moveStr(m).c_str());
            if (sc > MATE_BOUND) printf("  (движок видит мат: %s)", scoreStr(sc).c_str());
            else if (sc < -MATE_BOUND) printf("  (вы выигрываете: %s)", scoreStr(-sc).c_str());
            printf("\n");
            make(p, m); played.push_back(m);
        }
    }
    verbose = true;
}

int main() {
    initTables();
    ttResize(64);
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrTab[d][m] = (int)(0.75 + log((double)d) * log((double)m) / 2.25);
    gPos = new Pos();
    setFen(*gPos, STARTFEN);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "uci") {
            printf("id name ChessAI 1.0\nid author Claude\noption name Hash type spin default 64 min 1 max 4096\nuciok\n");
        } else if (cmd == "isready") {
            printf("readyok\n");
        } else if (cmd == "ucinewgame") {
            stopSearch(); ttResize((int)(TT.size() * sizeof(TTE) / 1048576 + 1)); memset(histTab, 0, sizeof histTab);
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            ss >> tok >> name >> tok >> val;
            if (name == "Hash") { stopSearch(); ttResize(std::max(1, std::min(4096, atoi(val.c_str())))); }
        } else if (cmd == "position") {
            stopSearch();
            std::string tok;
            ss >> tok;
            Pos *np = new Pos();
            if (tok == "startpos") setFen(*np, STARTFEN);
            else if (tok == "fen") {
                std::string fen;
                while (ss >> tok && tok != "moves") fen += tok + " ";
                if (!setFen(*np, fen)) setFen(*np, STARTFEN);
            }
            // повторно разберём ходы из исходной строки
            size_t mp = line.find(" moves ");
            if (mp != std::string::npos) {
                std::istringstream ms(line.substr(mp + 7));
                std::string mv;
                while (ms >> mv) {
                    Move m = parseMove(*np, mv);
                    if (!m) break;
                    make(*np, m);
                    if (np->n >= HMAX - MAXPLY - 8) { np->n = 0; }
                }
            }
            delete gPos; gPos = np;
        } else if (cmd == "go") {
            stopSearch();
            Limits lim; std::string tok;
            while (ss >> tok) {
                if (tok == "wtime") ss >> lim.wtime; else if (tok == "btime") ss >> lim.btime;
                else if (tok == "winc") ss >> lim.winc; else if (tok == "binc") ss >> lim.binc;
                else if (tok == "movestogo") ss >> lim.movestogo; else if (tok == "movetime") ss >> lim.movetime;
                else if (tok == "depth") ss >> lim.depth; else if (tok == "nodes") ss >> lim.nodes;
                else if (tok == "mate") ss >> lim.mate;
                else if (tok == "infinite") lim.infinite = true;
            }
            stopFlag = false;
            Pos *copy = new Pos(*gPos);
            worker = std::thread([copy, lim]() {
                Move m = think(*copy, lim);
                if (lim.infinite) while (!stopFlag) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                printf("bestmove %s\n", m ? moveStr(m).c_str() : "0000");
                fflush(stdout);
                delete copy;
            });
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "quit") {
            stopSearch(); break;
        } else if (cmd == "d") {
            printBoard(*gPos);
        } else if (cmd == "eval") {
            printf("eval (с точки зрения стороны хода): %d cp\n", evaluate(*gPos));
        } else if (cmd == "perft") {
            int d = 1; ss >> d;
            long long t = nowMs(); U64 c = perft(*gPos, d);
            printf("perft %d = %llu (%lld ms)\n", d, (unsigned long long)c, nowMs() - t);
        } else if (cmd == "play") {
            stopSearch(); playConsole(*gPos);
        }
    }
    stopSearch();
    return 0;
}
