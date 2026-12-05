"""simt - a Python model of a small SIMT GPU (written in ARCH 22).
Threads run RV32I code plus mul. At launch: a0 = global thread id, a1 = thread index in the block,
a2 = block id, a3 = threads per block, a4 - a7 = kernel arguments.
ebreak ends a thread, ecall is a barrier for all threads of a block.
Addresses >= 0x4000_0000 are the block's shared memory; all others are global memory."""
import rvasm
from rvasm import assemble, bits, sext, imm_i, imm_s, imm_b, imm_u, imm_j

rvasm.INSTRUCTIONS.update({'mul': ('R', 0x33, 0, 0x01)})          # GPU lanes can multiply
MASK32 = 0xFFFF_FFFF
SHARED_BASE = 0x4000_0000


def execute(regs, pc, w, load, store):
    """execute one instruction for one thread; returns (next_pc, event) with event None, 'exit', 'barrier'
       or ('mem', address) for loads/stores. regs is the thread's register list (modified in place)."""
    op, rd, f3 = bits(w, 6, 0), bits(w, 11, 7), bits(w, 14, 12)
    rs1, rs2, f7 = bits(w, 19, 15), bits(w, 24, 20), bits(w, 31, 25)
    a, b = regs[rs1], regs[rs2]
    sa, sb = sext(a, 32), sext(b, 32)
    nxt = (pc + 4) & MASK32
    result, event = None, None
    if op in (0x33, 0x13):
        if op == 0x13:
            b = imm_i(w) & MASK32
            sb = sext(b, 32)
            alt = f3 == 5 and f7 == 0x20
        else:
            alt = f7 == 0x20
        shamt = b & 31
        if op == 0x33 and f7 == 0x01:
            result = a * b if f3 == 0 else None                     # mul (other M instructions not supported)
        elif f3 == 0: result = a - b if alt else a + b
        elif f3 == 1: result = a << shamt
        elif f3 == 2: result = int(sa < sb)
        elif f3 == 3: result = int(a < b)
        elif f3 == 4: result = a ^ b
        elif f3 == 5: result = (sa >> shamt) if alt else (a >> shamt)
        elif f3 == 6: result = a | b
        else:         result = a & b
    elif op == 0x37:
        result = imm_u(w) << 12
    elif op == 0x17:
        result = pc + (imm_u(w) << 12)
    elif op == 0x03:
        address = (a + imm_i(w)) & MASK32
        result, event = load(address), ('mem', address)
    elif op == 0x23:
        address = (a + imm_s(w)) & MASK32
        store(address, b)
        event = ('mem', address)
    elif op == 0x63:
        taken = {0: a == b, 1: a != b, 4: sa < sb, 5: sa >= sb, 6: a < b, 7: a >= b}[f3]
        if taken:
            nxt = (pc + imm_b(w)) & MASK32
    elif op == 0x6F:
        result, nxt = pc + 4, (pc + imm_j(w)) & MASK32
    elif w == 0x00100073:
        return pc, 'exit'
    elif w == 0x00000073:
        return pc, 'barrier'
    else:
        raise RuntimeError(f'instruction {w:#010x} at {pc:#x} not supported on the GPU')
    if result is not None and rd != 0:
        regs[rd] = result & MASK32
    return nxt, event


class Warp:
    def __init__(self, block, first_thread, lanes, block_dim, args):
        self.block = block
        self.threads = []                                   # per lane: dict(regs, pc, done) or None
        for lane in range(lanes):
            tid = first_thread + lane
            if tid < block_dim:
                regs = [0] * 32
                regs[10], regs[11], regs[12], regs[13] = block.id * block_dim + tid, tid, block.id, block_dim
                for k, v in enumerate(args):
                    regs[14 + k] = v & MASK32
                self.threads.append({'regs': regs, 'pc': 0, 'done': False, 'at_barrier': False})
        self.ready_at = 0                                   # cycle at which the warp may issue again

    def active_pc(self):
        pcs = [t['pc'] for t in self.threads if not t['done'] and not t['at_barrier']]
        return min(pcs) if pcs else None                    # min-PC rule: lanes furthest behind go first

    def finished(self):
        return all(t['done'] for t in self.threads)


class Block:
    def __init__(self, block_id, shared_size):
        self.id = block_id
        self.shared = bytearray(shared_size)
        self.warps = []


class GPU:
    """a GPU with n_sm streaming multiprocessors; each runs up to max_warps warps of `lanes` threads"""

    def __init__(self, program, lanes=4, n_sm=1, max_warps=4, mem_latency=20, segment=16,
                 mem_size=0x10000, shared_size=1024, transaction_cycles=1, scheduler='round_robin'):
        self.program = program
        self.scheduler = scheduler                        # 'round_robin', or 'greedy': stay with a warp until it stalls
        self.transaction_cycles = transaction_cycles      # cycles one transaction occupies the SM's memory port
        self.lanes, self.n_sm, self.max_warps = lanes, n_sm, max_warps
        self.mem_latency, self.segment, self.shared_size = mem_latency, segment, shared_size
        self.mem = bytearray(mem_size)
        for i, word in enumerate(program['text']):
            self.mem[4 * i:4 * i + 4] = word.to_bytes(4, 'little')
        for i, word in enumerate(program['data']):
            self.mem[0x1000 + 4 * i:0x1000 + 4 * i + 4] = word.to_bytes(4, 'little')

    # ---- memory ----
    def read_word(self, address, block):
        if address >= SHARED_BASE:
            o = address - SHARED_BASE
            return int.from_bytes(block.shared[o:o + 4], 'little')
        return int.from_bytes(self.mem[address:address + 4], 'little')

    def write_word(self, address, value, block):
        if address >= SHARED_BASE:
            o = address - SHARED_BASE
            block.shared[o:o + 4] = (value & MASK32).to_bytes(4, 'little')
        else:
            self.mem[address:address + 4] = (value & MASK32).to_bytes(4, 'little')

    def words(self, address, n):
        return [sext(int.from_bytes(self.mem[address + 4 * i:address + 4 * i + 4], 'little'), 32) for i in range(n)]

    # ---- one warp instruction ----
    def issue(self, warp, cycle, sm):
        pc = warp.active_pc()
        w = int.from_bytes(self.mem[pc:pc + 4], 'little')
        block = warp.block
        addresses, n_active = [], 0
        for t in warp.threads:
            if t['done'] or t['at_barrier'] or t['pc'] != pc:
                continue                                        # lane is masked off this cycle
            n_active += 1
            nxt, event = execute(t['regs'], pc, w,
                                 lambda a: self.read_word(a, block),
                                 lambda a, v: self.write_word(a, v, block))
            if event == 'exit':
                t['done'] = True
            elif event == 'barrier':
                t['at_barrier'] = True
            else:
                t['pc'] = nxt
                if event:
                    addresses.append(event[1])
        self.stats['warp_instructions'] += 1
        self.stats['thread_instructions'] += n_active
        self.stats['lane_slots'] += self.lanes
        if addresses and addresses[0] < SHARED_BASE:            # global memory: coalesce into segments
            segments = len({a // self.segment for a in addresses})
            self.stats['transactions'] += segments
            busy = segments * self.transaction_cycles
            start = max(cycle, sm['mem_free'])
            sm['mem_free'] = start + busy                       # the memory port serves one transaction at a time
            warp.ready_at = start + busy - 1 + self.mem_latency
        else:
            warp.ready_at = cycle + 1
        # barrier release: when every unfinished thread of the block waits at the barrier
        threads = [t for wp in block.warps for t in wp.threads]
        if any(t['at_barrier'] for t in threads) and all(t['done'] or t['at_barrier'] for t in threads):
            for t in threads:
                if t['at_barrier']:
                    t['at_barrier'] = False
                    t['pc'] += 4
            self.stats['barriers'] += 1

    # ---- the kernel launch ----
    def launch(self, grid, block_dim, args=(), max_cycles=10_000_000):
        self.stats = dict(cycles=0, warp_instructions=0, thread_instructions=0, lane_slots=0,
                          transactions=0, barriers=0, idle_sm_cycles=0)
        warps_per_block = -(-block_dim // self.lanes)
        if warps_per_block > self.max_warps:
            raise ValueError('block too large for one SM')
        pending = list(range(grid))
        sms = [{'warps': [], 'next': 0, 'mem_free': 0} for _ in range(self.n_sm)]
        cycle = 0
        while pending or any(sm['warps'] for sm in sms):
            for sm in sms:
                # dispatcher: give the SM new blocks while it has room for their warps
                while pending and len(sm['warps']) + warps_per_block <= self.max_warps:
                    b = Block(pending.pop(0), self.shared_size)
                    b.warps = [Warp(b, k * self.lanes, self.lanes, block_dim, args) for k in range(warps_per_block)]
                    sm['warps'] += b.warps
                # scheduler: round-robin over warps that are ready (greedy: the last warp first)
                n = len(sm['warps'])
                chosen = None
                last = sm.get('last')
                if self.scheduler == 'greedy' and last in sm['warps'] and last.ready_at <= cycle \
                        and last.active_pc() is not None:
                    chosen = last
                for k in range(n if chosen is None else 0):
                    wp = sm['warps'][(sm['next'] + k) % n]
                    if wp.ready_at <= cycle and wp.active_pc() is not None:
                        chosen = wp
                        sm['next'] = (sm['next'] + k + 1) % n
                        break
                sm['last'] = chosen
                if chosen:
                    self.issue(chosen, cycle, sm)
                elif sm['warps']:
                    self.stats['idle_sm_cycles'] += 1
                sm['warps'] = [wp for wp in sm['warps'] if not wp.finished()]
            cycle += 1
            if cycle > max_cycles:
                raise RuntimeError('kernel did not finish')
        self.stats['cycles'] = cycle
        self.stats['lane_utilisation'] = self.stats['thread_instructions'] / max(self.stats['lane_slots'], 1)
        return self.stats


def run_threads_sequentially(program, grid, block_dim, args=(), mem_size=0x10000):
    """reference: run every thread alone, one after the other (valid for kernels without barriers)"""
    gpu = GPU(program, lanes=1, mem_size=mem_size)
    for b in range(grid):
        block = Block(b, gpu.shared_size)
        for tid in range(block_dim):
            regs = [0] * 32
            regs[10], regs[11], regs[12], regs[13] = b * block_dim + tid, tid, b, block_dim
            for k, v in enumerate(args):
                regs[14 + k] = v & MASK32
            pc = 0
            for _ in range(1_000_000):
                w = int.from_bytes(gpu.mem[pc:pc + 4], 'little')
                pc, event = execute(regs, pc, w, lambda a: gpu.read_word(a, block),
                                    lambda a, v: gpu.write_word(a, v, block))
                if event == 'exit':
                    break
                if event == 'barrier':
                    raise RuntimeError('barriers need the GPU model')
    return gpu
