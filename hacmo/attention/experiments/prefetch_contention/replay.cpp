// One process = one independent TP2 step x TP1 window x policy.
// Units: 19200 ticks/ns. 32 bytes/transaction. No time rescaling after issue.
// XY links, Ramulator callbacks and expert tile dependencies share one clock.
// The driver supplies actual TP3 phase floors and one die's TP2 traffic.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>
#ifdef NDEBUG
#error This replay requires assertions.
#endif
#include "base/base.h"
#include "base/config.h"
#include "frontend/frontend.h"
#include "memory_system/memory_system.h"
using namespace std;
using T = long long;
constexpr T ns = 19200, us = ns * 1000, ck = 16384, byteTime = 75, hop = 2 * ns;
constexpr int L = 68, C = L * L, N = 8, PACK = 1024, TX = 32, MAXT = 32;
const int edge[] = {34, 67 * 68 + 34, 34 * 68, 34 * 68 + 67};
int hcore(int p) { return (p < 4 ? 0 : 67 * 68) + 8 + (p % 4) * 17; }
T expertBase = 0, now = 0;
T readCap = 512 * 1024, egressStalls = 0, hiCap = 0, bytesHops = 0;
T buf[16] = {}, peakBuf[16] = {};
int peakTransit = 0;
double uu(T t) { return double(t) / us; }
T tt(double t) { return llround(t * us); }
T D, B, F, dEnd = 0, cStart = 0, release = 0;
int step, calls, traffic[4], tiles = 8, look = 2, credits = 32;
string policy, win;

enum Cat { P, DEM, REM, FILL, DIS, COM, X, W, MW, MR, Y, NC };
const char *cats[] = {"pref",  "demand", "remote",   "fill",    "dispatch", "combine",
                      "input", "weight", "midwrite", "midread", "output"};
struct Op {
  int cat, port, a, b, bytes, group; // P: owner=a, user=b. DEM: consumer=a, fill=b. expert: core=a.
  T addr;
  int delivered = 0, accepted = 0;
  T memT = 0, sram = 0, issue = 0;
  bool started = false, done = false;
  bool wr() const { return cat == MW || cat == Y; }
  bool wanted() const { return cat == P && b >= 0; }
  bool low() const { return cat == P && !(release && b >= 0); }
};
vector<Op> ops;
struct Barrier {
  int left;
  function<void()> cb;
};
vector<Barrier> groups;
int makeBarrier(function<void()> f) {
  groups.push_back({0, move(f)});
  return groups.size() - 1;
}
void arrived(int i) {
  auto &o = ops[i];
  assert(!o.done);
  o.done = true;
  if (o.group >= 0) {
    auto &g = groups[o.group];
    assert(g.left > 0);
    if (!--g.left) {
      auto cb = move(g.cb);
      cb();
    }
  }
}
int makeop(int cat, int p, int a, int b, int bytes, T addr = 0, int g = -1) {
  if (g >= 0)
    groups[g].left++;
  ops.push_back({cat, p, a, b, bytes, g, addr});
  return ops.size() - 1;
}
T issued[NC] = {}, acked[NC] = {}, netsent[NC] = {}, netrecv[NC] = {}, lastNet[NC] = {},
  lastHB[NC] = {};
T preD = 0, preC = 0, preM = 0, preExpert = 0, collide = 0, pressure = 0, blocked = 0, stalls = 0,
  hiLow = 0, lowAge = 0;
T dispatchNet = 0, combineNet = 0, useful = 0, core[C] = {}, readyMax = 0, Ncomp = 0, usedLate = 0;
int totalAcc = 0;
enum Kind { TIMER, INJECT, ARRIVE, FREE, TRY };
struct Event {
  T t;
  int type, arg;
  bool operator<(const Event &other) const {
    return tie(t, type, arg) > tie(other.t, other.type, other.arg);
  }
};
struct Bin {
  vector<Event> q;
};
vector<Bin> timeline(1250000);
size_t pending = 0;
vector<function<void()>> actions;
void event(T t, int type, int arg) {
  assert(t >= now && t / ck < (T)timeline.size());
  auto &q = timeline[t / ck].q;
  q.push_back({t, type, arg});
  push_heap(q.begin(), q.end());
  pending++;
}
void after(T t, function<void()> f) {
  actions.push_back(move(f));
  event(t, TIMER, actions.size() - 1);
}
void startMem(int);
void networkDone(int, int);
void sendNet(int, int, int, int, int);
struct Packet {
  int op, cat, loc, dst, bytes, next = -1;
  T birth;
  bool transit = false;
};
vector<Packet> packets;
struct Queue {
  int head = -1, tail = -1;
  void push(int p) {
    packets[p].next = -1;
    if (head < 0)
      head = p;
    else
      packets[tail].next = p;
    tail = p;
  }
  int pop() {
    int r = head;
    head = packets[r].next;
    return r;
  }
};
// Credit is held through the next serialization. Speculation cannot exhaust all credits.
struct Link {
  Queue hp, lp;
  int held = 0;
  bool busy = false, queued = false, transit = false;
  vector<int> blockedLinks;
  T busyT = 0, lowUntil = 0;
};
vector<Link> links(C * 4);
int path(int cur, int dst) {
  if (cur == dst)
    return -1;
  int i = cur % L, j = dst % L;
  int dir = (i != j) ? int(i > j) : 2 + int(cur > dst);
  return 4 * cur + dir;
}
int nextNode(int cur, int k) {
  static int inc[] = {1, -1, L, -L};
  return cur + inc[k % 4];
}
void tryLater(int k) {
  auto &l = links[k];
  if (!l.queued && !l.busy) {
    l.queued = true;
    event(now, TRY, k);
  }
}
void tryLink(int k) {
  auto &l = links[k];
  l.queued = false;
  if (l.busy || (l.hp.head < 0 && l.lp.head < 0))
    return;
  bool low = l.hp.head < 0;
  auto &q = low ? l.lp : l.hp;
  auto &p = packets[q.head];
  int dst = nextNode(p.loc, k), to = path(dst, p.dst);
  if (to >= 0) {
    auto &n = links[to];
    if (n.held >= credits - (low ? min(4, credits / 4) : 0)) {
      if (find(n.blockedLinks.begin(), n.blockedLinks.end(), k) == n.blockedLinks.end())
        n.blockedLinks.push_back(k);
      blocked++;
      return;
    }
    ++n.held;
    peakTransit = max(peakTransit, n.held);
    assert(n.held <= credits);
  }
  int idx = q.pop();
  auto &o = ops[p.op];

  l.transit = p.transit;
  if (!l.transit && (p.cat == P || p.cat == DEM || (p.cat >= X && !o.wr()))) {
    assert(p.loc == hcore(o.port));
    int z = o.port;
    buf[z] -= o.bytes;
    assert(buf[z] >= 0);
  }
  bytesHops += p.bytes;
  p.loc = dst;
  l.busy = true;
  T dur = byteTime * p.bytes;
  l.busyT += dur;
  if (low)
    l.lowUntil = now + dur;
  event(now + dur, FREE, k);
  event(now + dur + hop, ARRIVE, idx);
}
void linkEnter(int i, bool injection) {
  auto &p = packets[i];
  int k = path(p.loc, p.dst);
  if (k < 0) {
    if (injection && (p.cat == P || p.cat == DEM || (p.cat >= X && !ops[p.op].wr()))) {
      auto &o = ops[p.op];
      int z = o.port;
      buf[z] -= o.bytes;
      assert(buf[z] >= 0);
    }
    netrecv[p.cat] += p.bytes;
    lastNet[p.cat] = now;
    networkDone(p.op, p.cat);
    return;
  }
  auto &l = links[k];
  p.transit = !injection;
  bool low = p.cat == P && ops[p.op].low();
  if (!low && now < l.lowUntil)
    hiLow++;
  (low ? l.lp : l.hp).push(i);
  tryLater(k);
}
void sendNet(int i, int cat, int src, int dst, int bytes) {
  assert(src >= 0 && src < C && dst >= 0 && dst < C && bytes > 0);
  packets.push_back({i, cat, src, dst, bytes, -1, now});
  netsent[cat] += bytes;
  event(now, INJECT, packets.size() - 1);
}
// Only after Combine has completed may actual IDs promote predicted KV.
void promote() {
  for (int k = 0; k < (int)links.size(); k++) {
    auto &l = links[k];
    Queue keep;
    bool any = false;
    while (l.lp.head >= 0) {
      int n = l.lp.pop();
      if (ops[packets[n].op].wanted()) {
        l.hp.push(n);
        any = true;
      } else
        keep.push(n);
    }
    l.lp = keep;
    if (any)
      tryLater(k);
  }
}
void process(T end) {
  auto &q = timeline[end / ck].q;
  while (!q.empty() && q.front().t <= end) {
    pop_heap(q.begin(), q.end());
    auto e = q.back();
    q.pop_back();
    pending--;
    now = e.t;
    switch (e.type) {
    case TIMER: {
      auto f = move(actions[e.arg]);
      f();
      break;
    }
    case INJECT:
    case ARRIVE:
      linkEnter(e.arg, e.type == INJECT);
      break;
    case FREE: {
      auto &l = links[e.arg];
      l.busy = false;
      if (l.transit) {
        assert(l.held > 0);
        --l.held;
      }
      for (int k : l.blockedLinks)
        tryLater(k);
      l.blockedLinks.clear();
      tryLater(e.arg);
      break;
    }
    case TRY:
      tryLink(e.arg);
      break;
    }
  }
}
// A full 32 B transaction, retained through acceptance and completion.
struct Tx {
  int op, offset;
};
struct Port {
  Ramulator::IMemorySystem *mem = nullptr;
  deque<Tx> hp, lp;
  deque<int> stageH, stageL;
  int id = 0;
  int highChannel[16] = {};
  int outstanding = 0, outstandingP = 0;
  T retract = 0, blockedLP = 0;
  bool canReclaim = false;
  T waits = 0, low = 0, high = 0;
  void init() {
    auto cfg = YAML::LoadFile("hbm.yaml");
    auto fe = Ramulator::Factory::create_frontend(cfg);
    mem = Ramulator::Factory::create_memory_system(cfg);
    fe->connect_memory_system(mem);
    mem->connect_frontend(fe);
  }
  void push(int i) {
    auto &o = ops[i];
    auto &q = o.low() ? lp : hp;
    assert(!(o.bytes % TX) && !o.started);
    o.started = true;
    if (o.wr())
      for (int b = 0; b < o.bytes; b += TX)
        q.push_back({i, b});
    else
      (o.low() ? stageL : stageH).push_back(i);
  }
  // Reclaim unissued speculative blocks on priority traffic. Keep every
  // partially accepted packet and its SRAM bridge reservation intact.
  void reclaim() {
    if (!canReclaim)
      return;
    canReclaim = false;
    deque<Tx> keep;
    vector<int> rollback;
    for (auto t : lp) {
      auto &o = ops[t.op];
      assert(o.cat == P);
      if (o.accepted) {
        keep.push_back(t);
        continue;
      }
      if (!t.offset) {
        rollback.push_back(t.op);
        buf[id] -= o.bytes;
        retract += o.bytes;
        assert(buf[id] >= 0);
      }
    }
    assert(keep.size() + rollback.size() * 24 == lp.size());
    sort(rollback.begin(), rollback.end());
    lp.swap(keep);
    stageL.insert(stageL.begin(), rollback.begin(), rollback.end());
  }
  void stage(bool low) {
    auto &s = low ? stageL : stageH;
    auto &q = low ? lp : hp;
    T limit = low ? readCap * 3 / 4 : readCap;
    while (!s.empty()) {
      int i = s.front();
      auto &o = ops[i];
      assert(o.low() == low);
      if (buf[id] + o.bytes > limit) {
        egressStalls++;
        if (!low)
          hiCap++;
        return;
      }
      s.pop_front();
      if (low)
        canReclaim = true;
      buf[id] += o.bytes;
      peakBuf[id] = max(peakBuf[id], buf[id]);
      for (int b = 0; b < o.bytes; b += TX)
        q.push_back({i, b});
    }
  }
  void lift() {
    deque<Tx> rest;
    for (auto t : lp)
      (ops[t.op].wanted() ? hp : rest).push_back(t);
    lp.swap(rest);
    deque<int> later;
    for (int i : stageL)
      (ops[i].wanted() ? stageH : later).push_back(i);
    stageL.swap(later);
  }
  void admit();
};
constexpr int np = N;
Port ports[np];
void startMem(int i) {
  auto &o = ops[i];
  ports[o.port].push(i);
}
void Port::admit() {
  // Original TimedTrace semantics: 16 attempts per port and cycle, FIFO retries.
  // Expert reads/writes and demands have admission priority. A controller
  // acceptance is non-revocable, including at phase changes.
  bool allow = policy != "O_comm" || !dEnd || cStart;
  int budget = 16;
  if (!stageH.empty() || !hp.empty() || !allow)
    reclaim();
  stage(false);
  if ((!hp.empty() || !stageH.empty()) && (!lp.empty() || !stageL.empty()))
    collide++;
  for (int lowq = 0; lowq < 2; lowq++) {
    if (lowq && (!allow || !hp.empty() || !stageH.empty()))
      return;
    if (lowq)
      stage(true);
    auto &q = lowq ? lp : hp;
    int count = min((int)q.size(), budget);
    for (int x = 0; x < count; x++) {
      auto [i, b] = q.front();
      q.pop_front();
      auto &o = ops[i];
      budget--;
      assert(lowq == o.low());
      int channel = ((o.addr + b) >> 5) & 15;
      // No lower-priority acceptance until previously accepted normal
      // transactions on this physical channel have completed their callbacks.
      if (lowq && highChannel[channel] > 0) {
        blockedLP++;
        q.push_back({i, b});
        continue;
      }
      Ramulator::Request r(o.addr + b, o.wr() ? 1 : 0, -1, [this, i](Ramulator::Request &req) {
        auto &op = ops[i];
        outstanding--;
        if (req.scratchpad[0]) {
          int ch = (req.addr >> 5) & 15;
          assert(req.addr_vec[0] == ch);
          --highChannel[ch];
          assert(highChannel[ch] >= 0);
        }
        outstandingP -= op.cat == P;
        assert(outstanding >= 0 && outstandingP >= 0);
        op.delivered += TX;
        acked[op.cat] += TX;
        lastHB[op.cat] = now;
        assert(op.delivered <= op.accepted);
        if (op.delivered == op.bytes) {
          op.memT = now;
          if (op.wr()) {
            arrived(i);
            return;
          }
          T nt = op.cat == P || op.cat == DEM ? ((now + 10 * ns - 1) / (10 * ns)) * 10 * ns : now;
          if (nt == now)
            sendNet(i, op.cat, hcore(op.port), op.a, op.bytes);
          else
            event(nt, INJECT, ([&]() {
                    packets.push_back({i, op.cat, hcore(op.port), op.a, op.bytes, -1, nt});
                    netsent[op.cat] += op.bytes;
                    return int(packets.size() - 1);
                  })());
        }
      });
      r.scratchpad[0] = !lowq;
      if (mem->send(r)) {
        highChannel[channel] += !lowq;
        if (!o.accepted)
          o.issue = now;
        if (o.cat == P && dEnd && !cStart) {
          preExpert += TX;
          assert(policy != "O_comm");
        }
        if (o.cat >= X && outstandingP)
          pressure++;
        outstanding++;
        outstandingP += o.cat == P;
        issued[o.cat] += TX;
        o.accepted += TX;
        assert(o.accepted <= o.bytes);
        (lowq ? low : high) += TX;
      } else {
        q.push_back({i, b});
        waits++;
      }
    }
  }
}
vector<int> pf, dem, res;
// The conference sparse-core proxy excludes projections and indexing.
void compute(int c) {
  assert(release && now >= release);
  Ncomp++;
  core[c] = max(core[c], now) + llround(294912. * C / 2250.e6 * us);
  useful = max(useful, core[c]);
  readyMax = max(readyMax, now);
}
void servePref(int i) {
  auto &o = ops[i];
  assert(release && o.sram && o.b >= 0 && now >= o.sram);
  if (o.a == o.b)
    compute(o.b);
  else
    sendNet(i, REM, o.a, o.b, 656);
}
void networkDone(int i, int cat) {
  auto &o = ops[i];
  if (cat == REM) {
    compute(o.cat == P ? o.b : o.a);
    return;
  }
  if (cat == FILL)
    return;
  if (o.wr()) {
    startMem(i);
    return;
  }
  if (o.cat == P || o.cat == DEM || o.cat >= X)
    assert(o.memT && now >= o.memT);
  if (cat == P) {
    o.sram = now;
    if (release && o.wanted())
      servePref(i);
  }
  if (cat == DEM) {
    compute(o.a);
    if (o.b >= 0 && o.b != o.a)
      sendNet(i, FILL, o.a, o.b, 656);
  }
  arrived(i);
}
int incompleteUsed = 0, unissuedUsed = 0;
void attention() {
  assert(!release && combineNet && now >= combineNet && now >= cStart + B);
  release = now;
  preM = acked[P];
  promote();
  for (int z = 0; z < np; z++) {
    ports[z].reclaim();
    ports[z].lift();
  }
  for (int i : dem)
    startMem(i);
  for (int i : pf)
    if (ops[i].wanted()) {
      if (ops[i].sram)
        servePref(i);
      else {
        incompleteUsed++;
        unissuedUsed += !ops[i].accepted;
      }
    }
  for (int i : res) {
    auto &o = ops[i];
    if (o.cat == REM)
      sendNet(i, REM, o.b, o.a, 656);
    else
      compute(o.a);
    arrived(i);
  }
}
void background(int cat, function<void()> cb) {

  int g = makeBarrier(cb), idx = 0;
  for (int j = 0; j < 2; j++) {
    int total = traffic[(cat == DIS ? 0 : 2) + j];
    idx = 0;
    for (int c = 0; c < C; c++) {
      if (find(begin(edge), end(edge), c) != end(edge))
        continue;
      int p = edge[idx % 4], size = total / (C - 4) + (idx < total % (C - 4));
      idx++;
      for (int r = 0; r < size; r += PACK) {
        int b = min(size - r, PACK);
        int i = makeop(cat, -1, c, p, b, 0, g);
        sendNet(i, cat, j ? c : p, j ? p : c, b);
      }
    }
  }
}
// A single MAC resource serves both experts. Reads can run ahead by two tiles.
struct Expert {
  int e, n, done = 0;
  bool active = false, hasX = false;
  T start = 0, firstMAC = 0, finishMAC = 0, end = 0, readB = 0, writeB = 0, computeT = 0;
  bool G[MAXT] = {}, H[MAXT] = {}, R[MAXT] = {}, gStarted[MAXT] = {}, dStarted[MAXT] = {};
  void launch();
  void preStage(int);
  void xfer(int cat, int part, int offset, int len, function<void()> cb);
  void mac(int k, bool down);
} expm[2];
bool busy = false;
void schedule() {
  if (busy)
    return;
  for (auto &e : expm)
    if (e.active && e.hasX) {
      for (int k = 0; k < tiles; k++)
        if (e.H[k] && e.R[k] && !e.dStarted[k]) {
          e.mac(k, true);
          return;
        }
      for (int k = 0; k < tiles; k++)
        if (e.G[k] && !e.gStarted[k]) {
          e.mac(k, false);
          return;
        }
    }
}
void checkExpert() {
  if (cStart || !dEnd || now < dEnd + F || !expm[0].end || !expm[1].end)
    return;
  cStart = now;
  preC = acked[P];
  background(COM, [] {
    combineNet = now;
    after(max(now, cStart + B), attention);
  });
}
// Distinct synthetic address regions. Striping by 1 KiB, 8 ports.
// Per-tile intermediate write and read share the exact same addresses.
void Expert::xfer(int cat, int part, int offset, int len, function<void()> cb) {
  int g = makeBarrier(cb);
  bool wr = cat == MW || cat == Y;
  (wr ? writeB : readB) += len;
  assert(len > 0 && !(len % 32) && !(offset % 32));
  for (int t = offset; t < offset + len;) {
    int seq = t / PACK, p = seq % 8, r = seq / 8, j = t % PACK;
    int b = min(PACK - j, offset + len - t);
    T a = expertBase + T(e) * 128 * 1024 * 1024 + T(part) * 16 * 1024 * 1024 + T(r) * PACK + j;
    int pos = (r * 137 + e * 59 + part * 29) % (17 * 34);
    int c = ((p % 4) * 17 + pos % 17 + L * (pos / 17 + (p / 4) * 34));
    int i = makeop(cat, p, c, -1, b, a, g);
    if (wr)
      sendNet(i, cat, c, hcore(p), b);
    else
      startMem(i);
    t += b;
  }
}
void Expert::preStage(int k) {
  if (k >= tiles)
    return;
  int a = 2 * 7168 * 2048 / tiles, b = a / 2;
  xfer(W, 0, k * a, a, [this, k]() {
    G[k] = true;
    schedule();
  });
  xfer(W, 1, k * b, b, [this, k]() {
    H[k] = true;
    schedule();
  });
}
void Expert::mac(int k, bool down) {
  assert(!busy && hasX && active);
  if (!firstMAC)
    firstMAC = now;
  busy = true;
  T dur = llround(us * (down ? 2. : 4.) * 7168 * 2048 * n / tiles / 1979e6);
  computeT += dur;
  if (down)
    dStarted[k] = true;
  else {
    gStarted[k] = true;
    preStage(k + look);
  }
  after(now + dur, [this, k, down]() {
    busy = false;
    if (!down) {
      int size = n * 7168 / tiles;
      xfer(MW, 3, k * size, size, [this, k, size]() {
        xfer(MR, 3, k * size, size, [this, k]() {
          R[k] = true;
          schedule();
        });
      });
    } else if (++done == tiles) {
      finishMAC = now;
      xfer(Y, 4, 0, 14336 * n, [this]() {
        end = now;
        checkExpert();
      });
    }
    schedule();
  });
}
void Expert::launch() {
  assert(!active);
  active = true;
  start = now;
  xfer(X, 2, 0, 14336 * n, [this]() {
    hasX = true;
    schedule();
  });
  for (int i = 0; i < look; i++)
    preStage(i);
}
// Shared expert starts with Dispatch. The routed expert waits for Dispatch.
void start() {
  expm[0].e = 0;
  expm[0].n = 32;
  expm[1].e = 1;
  expm[1].n = calls;
  for (int i : pf)
    startMem(i);
  expm[0].launch();
  background(DIS, [] {
    dispatchNet = now;
    after(max(D, now), [] {
      dEnd = now;
      preD = acked[P];
      expm[1].launch();
      after(dEnd + F, checkExpert);
    });
  });
}
void load(string fname) {
  ifstream in(fname);
  assert(in);
  int p, a, b;
  T addr;
  char cat;
  while (in >> cat >> p >> addr >> a >> b) {
    if (cat == 'P') {
      pf.push_back(makeop(P, p, a, b, 768, addr));
      totalAcc += b >= 0;
    } else if (cat == 'D') {
      dem.push_back(makeop(DEM, p, a, b, 768, addr));
      totalAcc++;
    } else {
      assert(cat == 'R' || cat == 'L');
      res.push_back(makeop(cat == 'R' ? REM : -1, p, a, b, 656));
      totalAcc++;
    }
  }
  assert(totalAcc > 64000 && totalAcc <= 65536 && ((policy == "S") == pf.empty()));
}
void report() {
  assert(Ncomp == totalAcc && useful >= release && dEnd >= D && cStart >= dEnd + F);
  assert((expm[1].start == dEnd && expm[1].end <= cStart && expm[0].end <= cStart));
  int h = 0, r = 0, used = 0, rd = 0, rc = 0, ru = 0;
  T tail = 0, lateSum = 0, lateMax = 0;
  for (auto &o : ops) {
    assert(o.done);
    if (o.port >= 0)
      assert(o.started && o.accepted == o.bytes && o.delivered == o.bytes && o.memT > o.issue);
    if (o.cat == P) {
      h += o.memT <= release;
      r += o.sram <= release;
      rd += o.sram <= dEnd;
      rc += o.sram <= cStart;
      assert(o.sram >= o.memT);
      tail = max(tail, o.sram);
      if (o.wanted()) {
        used++;
        ru += o.sram <= release;
        lateSum += max(T(0), o.sram - release);
        lateMax = max(lateMax, o.sram - release);
      }
    }
    if (o.cat == DEM)
      assert(o.issue >= release);
  }
  assert(incompleteUsed >= used - ru);
  for (int c = 0; c < NC; c++)
    assert(issued[c] == acked[c] && netsent[c] == netrecv[c]);
  for (auto &l : links)
    assert(!l.busy && !l.held && l.hp.head == -1 && l.lp.head == -1);
  assert(acked[P] == 768 * (T)pf.size() && acked[DEM] == 768 * (T)dem.size());
  {
    assert(acked[W] == 2 * 44040192 && acked[X] == 14336 * (calls + 32) && acked[Y] == acked[X] &&
           acked[MW] == acked[MR] && acked[MW] * 2 == acked[X]);
    for (auto &e : expm) {
      assert(e.readB + e.writeB == 44040192 + 43008 * e.n);
      assert(e.end > e.finishMAC && e.finishMAC > e.firstMAC && e.firstMAC > e.start);
    }
  }
  assert(netrecv[DIS] == traffic[0] + traffic[1] && netrecv[COM] == traffic[2] + traffic[3]);
  cout << fixed << setprecision(9) << "{\"policy\":\"" << policy << "\",\"window\":\"" << win
       << "\"";
  auto val = [](string s, auto v) { cout << ",\"" << s << "\":" << v; };
  val("strict", 1);
  val("step", step);
  val("calls", calls);
  val("access", totalAcc);
  val("P", pf.size());
  val("used", used);
  val("dem", dem.size());
  val("P_HBM", h);
  val("P_ready", r);
  val("used_ready", ru);
  val("P_dispatch", rd);
  val("P_compute", rc);
  val("used_late", used - ru);
  val("same_tick", incompleteUsed - used + ru);
  val("used_unissued", unissuedUsed);
  val("wait_max_us", uu(lateMax));
  val("wait_sum_us", uu(lateSum));
  val("P_last_us", uu(tail));
  val("dispatch_net_us", uu(dispatchNet));
  val("dispatch_us", uu(dEnd));
  val("floor_us", uu(F));
  val("compute_us", uu(cStart - dEnd));
  val("combine_start_us", uu(cStart));
  val("combine_net_us", uu(combineNet - cStart));
  val("combine_us", uu(release - cStart));
  val("nominal_us", uu(D + F + B));
  val("moe_us", uu(release));
  val("attention_us", uu(useful - release));
  val("total_us", uu(useful));
  val("activation_ready_us", uu(readyMax));
  val("drain_us", uu(max(useful, now)));
  val("P_d_bytes", preD);
  val("P_c_bytes", preC);
  val("P_m_bytes", preM);
  val("P_expert_issue", preExpert);
  val("pending_both_portticks", collide);
  val("expert_accepted_with_prefetch", pressure);
  val("blocked_hops", blocked);
  val("peak_transit", peakTransit);
  val("B_hops", bytesHops);
  val("egress_capacity", readCap);
  val("egress_stalls", egressStalls);
  val("egress_high_stalls", hiCap);
  val("hp_arrival_during_lp", hiLow);
  for (int z = 0; z < np; z++) {
    string p = "p" + to_string(z) + "_";
    auto &v = ports[z];
    for (int x : v.highChannel)
      assert(!x);
    val(p + "retracted_B", v.retract);
    val(p + "lp_defers", v.blockedLP);
    assert(!buf[z]);
    val(p + "peak", peakBuf[z]);
    val(p + "retries", v.waits);
    val(p + "high_B", v.high);
    val(p + "low_B", v.low);
  }
  for (auto &e : expm) {
    string s = e.e ? "routed_" : "shared_";
    val(s + "start", uu(e.start));
    val(s + "first_mac", uu(e.firstMAC));
    val(s + "last_mac", uu(e.finishMAC));
    val(s + "busy", uu(e.computeT));
    val(s + "end", uu(e.end));
    val(s + "duration", uu(e.end - e.start));
    val(s + "read_B", e.readB);
    val(s + "write_B", e.writeB);
  }
  for (int c = 0; c < NC; c++) {
    string s = cats[c];
    val(s + "_HBM_B", acked[c]);
    val(s + "_NoC_B", netrecv[c]);
    val(s + "_mem_last", uu(lastHB[c]));
    val(s + "_net_last", uu(lastNet[c]));
  }
  cout << "}\n";
}
int main(int argc, char **argv) {
  // window policy step calls d-in d-out c-in c-out compute-floor dispatch combine
  if (argc != 12)
    throw invalid_argument("Use run.py to prepare the trace and phase times");
  win = argv[1];
  policy = argv[2];
  step = stoi(argv[3]);
  calls = stoi(argv[4]);
  assert(policy == "S" || policy == "O_comm" || policy == "O_opportunistic");
  for (int i = 0; i < 4; i++)
    traffic[i] = stoi(argv[5 + i]);
  F = tt(stod(argv[9]));
  D = tt(stod(argv[10]));
  B = tt(stod(argv[11]));
  assert(F > 0 && D > 0 && B > 0 && calls > 0);
  ifstream b("trace/base");
  b >> expertBase;
  assert(expertBase);
  ops.reserve(450000);
  packets.reserve(600000);
  groups.reserve(300);
  actions.reserve(10000);
  load("trace/" + string(policy == "S" ? "S" : "O") + "-" + win + ".txt");
  for (int p = 0; p < np; p++) {
    ports[p].id = p;
    ports[p].init();
  }
  start();
  for (T t = 0;; t += ck) {
    process(t);
    now = t;
    bool trafficLive = false;
    for (int p = 0; p < np; p++) {
      auto &v = ports[p];
      v.admit();
      if (v.outstanding || !v.hp.empty() || !v.lp.empty() || !v.stageH.empty() || !v.stageL.empty())
        trafficLive = true;
    }
    if (!trafficLive && !pending)
      break;
    if (t > 900 * us)
      throw runtime_error("watchdog at 900us");
    process(t + ck - 1);
    vector<Event>().swap(timeline[t / ck].q);
    now = t + ck;
    for (int p = 0; p < np; p++)
      ports[p].mem->tick();
  }
  report();
}
