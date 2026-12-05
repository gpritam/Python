"""rv_gpu - a small SIMT GPU in MyHDL (written in ARCH 24 and 25).
Same programming model as simt.py (notebook 22)."""
from myhdl import (block, always, always_comb, always_seq, instance, Signal, intbv, enum, delay,
                   StopSimulation, ResetSignal)
from rv_single import control_unit, immediate_generator, alu, branch_unit, A_PC, A_ZERO, R_PC4, IMM_U

SHARED_BASE = 0x4000_0000
CoreState = enum('IDLE', 'INIT', 'SELECT', 'FETCH', 'EXEC', 'MEM', 'DONE')


@block
def simt_core(clk, rst, start, block_id, block_dim, args, gmem, busy, stats,
              lanes=4, warps=2, mem_latency=0, coalesce=False, segment_words=4, shared_words=256):
    """one SIMT core (streaming multiprocessor).
    start/block_id/block_dim/args: launch one block; busy = 1 until all its threads have finished.
    gmem: list of global memory word signals (shared by all cores). stats: dict of counter signals."""
    L, W = lanes, warps
    w32 = lambda: Signal(intbv(0)[32:])
    # ---------- per-thread state: flat lists indexed by warp * L + lane ----------
    pcs = [w32() for _ in range(W * L)]
    done = [Signal(bool(1)) for _ in range(W * L)]
    at_bar = [Signal(bool(0)) for _ in range(W * L)]
    ready_at = [w32() for _ in range(W)]                       # cycle from which a warp may issue again
    # ---------- register files: one per lane, holding all warps' registers ----------
    regs = [w32() for _ in range(L * W * 32)]                  # lane l, warp w, register r: (l*W + w)*32 + r
    shared = [w32() for _ in range(shared_words)]
    # ---------- control state ----------
    state = Signal(CoreState.IDLE)
    cycle, cur_pc, instr = w32(), w32(), w32()
    cur_warp = Signal(intbv(0, min=0, max=W))
    rr_next = Signal(intbv(0, min=0, max=W))
    mask = Signal(intbv(0)[L:])
    pending = Signal(intbv(0)[L:])                             # lanes still waiting in the MEM state
    init_step = Signal(intbv(0, min=0, max=W * 8 + 1))
    p_block, p_dim = w32(), w32()
    p_args = [w32() for _ in range(4)]
    # ---------- shared decode (one control unit, one immediate generator) ----------
    reg_write, mem_write, src_b_imm, branch, jump, jalr, halt, ecall = [Signal(bool(0)) for _ in range(8)]
    src_a, result_src = Signal(intbv(0)[2:]), Signal(intbv(0)[2:])
    imm_type, alu_op = Signal(intbv(0)[3:]), Signal(intbv(0)[4:])
    imm = w32()
    ctrl = control_unit(instr, reg_write, mem_write, src_a, src_b_imm, result_src, imm_type,
                        branch, jump, jalr, alu_op, halt, ecall)
    immgen = immediate_generator(instr, imm_type, imm)
    rs1, rs2, rd, f3 = instr(20, 15), instr(25, 20), instr(12, 7), instr(15, 12)
    is_mul = Signal(bool(0))
    is_load = Signal(bool(0))
    # ---------- per-lane datapath: operands, one ALU and one branch unit per lane ----------
    rd1, rd2, alu_a, alu_b, alu_res = [[w32() for _ in range(L)] for _ in range(5)]
    zero = [Signal(bool(0)) for _ in range(L)]
    taken = [Signal(bool(0)) for _ in range(L)]
    lane_alus = [alu(alu_op, alu_a[l], alu_b[l], alu_res[l], zero[l]) for l in range(L)]
    lane_brus = [branch_unit(f3, rd1[l], rd2[l], taken[l]) for l in range(L)]

    @always_comb
    def decode_extra():
        is_mul.next = instr[7:0] == 0x33 and instr[32:25] == 1
        is_load.next = instr[7:0] == 0x03

    @always_comb
    def operands():
        for l in range(L):
            base = (l * W + int(cur_warp)) * 32
            rd1[l].next = regs[base + int(rs1)] if rs1 != 0 else 0
            rd2[l].next = regs[base + int(rs2)] if rs2 != 0 else 0
            if src_a == A_PC:
                alu_a[l].next = cur_pc
            elif src_a == A_ZERO:
                alu_a[l].next = 0
            else:
                alu_a[l].next = regs[base + int(rs1)] if rs1 != 0 else 0
            if src_b_imm:
                alu_b[l].next = imm
            else:
                alu_b[l].next = regs[base + int(rs2)] if rs2 != 0 else 0

    @always_seq(clk.posedge, reset=rst)
    def controller():
        cycle.next = cycle + 1
        stats['cycles'].next = stats['cycles'] + (1 if state != CoreState.IDLE and state != CoreState.DONE else 0)
        if state == CoreState.IDLE:
            if start:
                p_block.next = block_id
                p_dim.next = block_dim
                for k in range(4):
                    p_args[k].next = args[k]
                init_step.next = 0
                state.next = CoreState.INIT
        elif state == CoreState.INIT:
            # one (warp, register) pair per cycle: a0 ... a7 for all lanes of the warp
            w, r = int(init_step) // 8, 10 + int(init_step) % 8
            for l in range(L):
                tid = w * L + l
                values = [p_block * p_dim + tid, tid, p_block, p_dim, p_args[0], p_args[1], p_args[2], p_args[3]]
                regs[(l * W + w) * 32 + r].next = values[r - 10] & 0xFFFFFFFF
                if r == 10:
                    pcs[w * L + l].next = 0
                    done[w * L + l].next = tid >= p_dim
                    at_bar[w * L + l].next = 0
            if r == 10:
                ready_at[w].next = 0
            if init_step == W * 8 - 1:
                state.next = CoreState.SELECT
            init_step.next = init_step + 1
        elif state == CoreState.SELECT:
            live = [k for k in range(W * L) if not done[k]]
            if not live:
                state.next = CoreState.DONE
            elif all(at_bar[k] for k in live):                  # barrier: every live thread is waiting
                for k in live:
                    at_bar[k].next = 0
                    pcs[k].next = pcs[k] + 4
                stats['barriers'].next = stats['barriers'] + 1
            else:
                chosen = -1
                for j in range(W):                              # round-robin over ready warps
                    w = (int(rr_next) + j) % W
                    runnable = [k for k in range(w * L, w * L + L) if not done[k] and not at_bar[k]]
                    if chosen < 0 and runnable and ready_at[w] <= cycle:
                        chosen = w
                if chosen < 0:
                    stats['idle'].next = stats['idle'] + 1
                else:
                    runnable = [k for k in range(chosen * L, chosen * L + L) if not done[k] and not at_bar[k]]
                    pc_min = min(int(pcs[k]) for k in runnable)  # the min-PC rule
                    m = 0
                    for k in runnable:
                        if pcs[k] == pc_min:
                            m |= 1 << (k - chosen * L)
                    cur_warp.next = chosen
                    rr_next.next = (chosen + 1) % W
                    cur_pc.next = pc_min
                    mask.next = m
                    state.next = CoreState.FETCH
        elif state == CoreState.FETCH:
            instr.next = gmem[int(cur_pc[16:2])]
            state.next = CoreState.EXEC
        elif state == CoreState.EXEC:
            stats['warp_instr'].next = stats['warp_instr'] + 1
            stats['thread_instr'].next = stats['thread_instr'] + bin(int(mask)).count('1')
            w = int(cur_warp)
            if instr[7:0] == 0x03 or instr[7:0] == 0x23:        # memory access: lanes are served in MEM
                pending.next = mask
                state.next = CoreState.MEM
            else:
                for l in range(L):
                    if mask[l]:
                        k = w * L + l
                        if instr == 0x00100073:                 # ebreak: the thread ends
                            done[k].next = 1
                        elif instr == 0x00000073:               # ecall: barrier
                            at_bar[k].next = 1
                        else:
                            if reg_write and rd != 0:
                                if result_src == R_PC4:
                                    value = cur_pc + 4
                                elif is_mul:
                                    value = (rd1[l] * rd2[l]) & 0xFFFFFFFF
                                else:
                                    value = alu_res[l]
                                regs[(l * W + w) * 32 + int(rd)].next = value
                            if jump or (branch and taken[l]):
                                pcs[k].next = (cur_pc + imm) & 0xFFFFFFFF
                            else:
                                pcs[k].next = cur_pc + 4
                state.next = CoreState.SELECT
        elif state == CoreState.MEM:
            # serve the pending lanes: one lane per cycle, or (coalesce) all lanes of one memory segment
            w = int(cur_warp)
            first = -1
            for l in range(L):
                if pending[l] and first < 0:
                    first = l
            seg = int(alu_res[first]) // (4 * segment_words)
            left = int(pending)
            for l in range(L):
                if pending[l] and (l == first or (coalesce and int(alu_res[l]) // (4 * segment_words) == seg)):
                    address = int(alu_res[l])
                    if address >= SHARED_BASE:
                        index, mem = (address - SHARED_BASE) >> 2, shared
                    else:
                        index, mem = address >> 2, gmem
                    if is_load:
                        if rd != 0:
                            regs[(l * W + w) * 32 + int(rd)].next = mem[index]
                    else:
                        mem[index].next = rd2[l]
                    pcs[w * L + l].next = cur_pc + 4
                    left &= ~(1 << l)
            if alu_res[first] < SHARED_BASE:
                stats['transactions'].next = stats['transactions'] + 1
            pending.next = left
            if left == 0:
                ready_at[w].next = cycle + mem_latency
                state.next = CoreState.SELECT
        elif state == CoreState.DONE:
            state.next = CoreState.IDLE

    @always_comb
    def status():
        busy.next = state != CoreState.IDLE

    return ctrl, immgen, lane_alus, lane_brus, decode_extra, operands, controller, status


def make_stats():
    return {name: Signal(intbv(0)[32:]) for name in ('cycles', 'warp_instr', 'thread_instr', 'transactions',
                                                       'barriers', 'idle')}


def make_gmem(program, words=4096):
    image = [0] * words
    for i, w in enumerate(program['text']):
        image[i] = w
    for i, w in enumerate(program['data']):
        image[0x1000 // 4 + i] = w
    return [Signal(intbv(v)[32:]) for v in image]


@block
def gpu(clk, rst, launch, grid, block_dim, args, gmem, finished, core_stats,
        n_cores=2, lanes=4, warps=2, mem_latency=0, coalesce=False):
    """n_cores SIMT cores and a block dispatcher; all cores share the global memory"""
    starts = [Signal(bool(0)) for _ in range(n_cores)]
    busies = [Signal(bool(0)) for _ in range(n_cores)]
    block_ids = [Signal(intbv(0)[32:]) for _ in range(n_cores)]
    cores = [simt_core(clk, rst, starts[c], block_ids[c], block_dim, args, gmem, busies[c], core_stats[c],
                       lanes, warps, mem_latency, coalesce) for c in range(n_cores)]
    next_block = Signal(intbv(0)[32:])
    running = Signal(bool(0))

    @always_seq(clk.posedge, reset=rst)
    def dispatcher():
        for c in range(n_cores):
            starts[c].next = 0
        finished.next = 0
        if launch and not running:
            running.next = 1
            next_block.next = 0
        elif running:
            nb = int(next_block)
            issued = False
            for c in range(n_cores):                              # give the next block to an idle core
                if not busies[c] and not starts[c] and nb < grid:
                    starts[c].next = 1
                    block_ids[c].next = nb
                    nb += 1
                    issued = True
            next_block.next = nb
            if nb >= grid and not issued and not any(busies) and not any(starts):
                running.next = 0
                finished.next = 1
    return cores, dispatcher


@block
def tb_gpu(program, launches, report, n_cores=2, lanes=4, warps=2, mem_latency=0, coalesce=False,
           max_cycles=500_000):
    """run a list of kernel launches [(grid, block_dim, args), ...] on the MyHDL GPU, one after the other;
       report gets the cycles of each launch, the final global memory and the core counters"""
    clk = Signal(bool(0))
    rst = ResetSignal(1, active=1, isasync=False)
    launch, finished = Signal(bool(0)), Signal(bool(0))
    grid, block_dim = Signal(intbv(0)[32:]), Signal(intbv(0)[32:])
    gmem = make_gmem(program)
    arg_signals = [Signal(intbv(0)[32:]) for _ in range(4)]
    core_stats = [make_stats() for _ in range(n_cores)]
    dut = gpu(clk, rst, launch, grid, block_dim, arg_signals, gmem, finished, core_stats,
              n_cores, lanes, warps, mem_latency, coalesce)

    @always(delay(5))
    def clock():
        clk.next = not clk

    @instance
    def host():
        yield clk.negedge
        rst.next = 0
        report['launch_cycles'] = []
        report['finished'] = True
        for g, bd, args in launches:
            grid.next, block_dim.next = g, bd
            for k, a in enumerate(list(args) + [0] * (4 - len(args))):
                arg_signals[k].next = a & 0xFFFFFFFF
            launch.next = 1
            yield clk.negedge
            launch.next = 0
            t = 0
            while not finished and t < max_cycles:
                yield clk.negedge
                t += 1
            report['launch_cycles'].append(t)
            report['finished'] = report['finished'] and bool(finished)
        report['cycles'] = sum(report['launch_cycles'])
        report['gmem'] = [int(w) for w in gmem]                 # snapshot before the simulation ends
        report['stats'] = [{k: int(v) for k, v in st.items()} for st in core_stats]
        raise StopSimulation
    return dut, clock, host


def words_from(report, address, n):
    out = []
    for i in range(n):
        v = report['gmem'][address // 4 + i]
        out.append(v - (1 << 32) if v >> 31 else v)
    return out


@block
def tb_core(program, block_ids, block_dim, args, report, lanes=4, warps=1, mem_latency=0, coalesce=False,
            max_cycles=200_000, trace_core=False):
    """run one SIMT core alone: launch the given blocks one after the other"""
    clk = Signal(bool(0))
    rst = ResetSignal(1, active=1, isasync=False)
    start, busy = Signal(bool(0)), Signal(bool(0))
    bid, bdim = Signal(intbv(0)[32:]), Signal(intbv(block_dim)[32:])
    arg_signals = [Signal(intbv(a & 0xFFFFFFFF)[32:]) for a in list(args) + [0] * (4 - len(args))]
    gmem = make_gmem(program)
    stats = make_stats()
    core = simt_core(clk, rst, start, bid, bdim, arg_signals, gmem, busy, stats, lanes, warps, mem_latency, coalesce)

    @always(delay(5))
    def clock():
        clk.next = not clk

    @instance
    def host():
        yield clk.negedge
        rst.next = 0
        t = 0
        for b in block_ids:
            bid.next, start.next = b, 1
            yield clk.negedge
            start.next = 0
            yield clk.negedge
            while busy and t < max_cycles:
                yield clk.negedge
                t += 1
        report['cycles'] = t
        report['gmem'] = [int(w) for w in gmem]
        report['stats'] = {k: int(v) for k, v in stats.items()}
        raise StopSimulation
    return core, clock, host
