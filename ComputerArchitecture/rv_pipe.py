"""rv_pipe - a 5-stage pipelined RV32I CPU in MyHDL (written in ARCH 15 and 16)."""
from myhdl import block, always, always_comb, always_seq, instance, Signal, intbv, delay, StopSimulation, ResetSignal
from rv_single import (alu, control_unit, immediate_generator, branch_unit, load_store_unit, data_memory,
                       rom_tuple, make_dmem, A_RS1, A_PC, A_ZERO, R_ALU, R_MEM, R_PC4)


@block
def register_file_wt(clk, we, ra1, ra2, wa, wd, rd1, rd2, sp_init=0x2000):
    """register file with write-through: a register written in this cycle is read with its NEW value"""
    regs = [Signal(intbv(sp_init if i == 2 else 0)[32:]) for i in range(32)]

    @always(clk.posedge)
    def write():
        if we and wa != 0:
            regs[int(wa)].next = wd

    @always_comb
    def read():
        if ra1 == 0:
            rd1.next = 0
        elif we and wa == ra1:
            rd1.next = wd                       # bypass the value being written
        else:
            rd1.next = regs[int(ra1)]
        if ra2 == 0:
            rd2.next = 0
        elif we and wa == ra2:
            rd2.next = wd
        else:
            rd2.next = regs[int(ra2)]
    return write, read


class PipeProbe:
    """what retires in the WB stage this cycle, plus the pc in every stage (for pipeline diagrams)"""
    def __init__(self):
        w32 = lambda: Signal(intbv(0)[32:])
        self.retire, self.reg_we, self.mem_we, self.halted, self.out_valid = [Signal(bool(0)) for _ in range(5)]
        self.pc, self.instr, self.reg_wd, self.mem_addr, self.mem_wdata, self.out_value = [w32() for _ in range(6)]
        self.reg_wa = Signal(intbv(0)[5:])
        self.mem_be = Signal(intbv(0)[4:])
        self.stage_pc = [w32() for _ in range(5)]           # IF, ID, EX, MEM, WB
        self.stage_valid = [Signal(bool(0)) for _ in range(5)]
        self.stall, self.flush = Signal(bool(0)), Signal(bool(0))


@block
def cpu_pipelined(clk, rst, text, dmem, probe, rom_bits=8, hazard_unit=True):
    """5-stage RV32I pipeline. hazard_unit=False: no forwarding, no stalls, no flushes (notebook 15);
       hazard_unit=True: forwarding, load-use stall, flush on taken branches and jumps (notebook 16)"""
    w32 = lambda: Signal(intbv(0)[32:])
    bit = lambda: Signal(bool(0))

    # ---------------- IF stage ----------------
    pc, next_pc, f_instr, f_pc4 = w32(), w32(), w32(), w32()
    # ---------------- IF/ID register ----------------
    d_pc, d_instr = w32(), w32()
    d_valid = bit()
    # ---------------- ID stage (decode) ----------------
    reg_write, mem_write, src_b_imm, branch, jump, jalr, halt, ecall = [bit() for _ in range(8)]
    src_a, result_src = Signal(intbv(0)[2:]), Signal(intbv(0)[2:])
    imm_type, alu_op = Signal(intbv(0)[3:]), Signal(intbv(0)[4:])
    d_imm, d_rd1, d_rd2 = w32(), w32(), w32()
    d_rs1 = Signal(intbv(0)[5:])
    d_rs2, d_rd = d_instr(25, 20), d_instr(12, 7)
    # ---------------- ID/EX register ----------------
    e_pc, e_instr, e_imm, e_rd1, e_rd2 = w32(), w32(), w32(), w32(), w32()
    e_rs1, e_rs2, e_rd = Signal(intbv(0)[5:]), Signal(intbv(0)[5:]), Signal(intbv(0)[5:])
    e_f3, e_src_a, e_result_src, e_alu_op = Signal(intbv(0)[3:]), Signal(intbv(0)[2:]), Signal(intbv(0)[2:]), Signal(intbv(0)[4:])
    e_valid, e_reg_write, e_mem_write, e_src_b_imm, e_branch, e_jump, e_jalr, e_halt, e_ecall = [bit() for _ in range(9)]
    # ---------------- EX stage ----------------
    fwd_a, fwd_b, alu_a, alu_b, alu_result, target = w32(), w32(), w32(), w32(), w32(), w32()
    zero, taken, redirect = bit(), bit(), bit()
    # ---------------- EX/MEM register ----------------
    m_pc, m_instr, m_alu, m_store, m_pc4, m_out = w32(), w32(), w32(), w32(), w32(), w32()
    m_rd, m_f3, m_result_src = Signal(intbv(0)[5:]), Signal(intbv(0)[3:]), Signal(intbv(0)[2:])
    m_valid, m_reg_write, m_mem_write, m_halt, m_ecall = [bit() for _ in range(5)]
    # ---------------- MEM stage ----------------
    mem_word, load_value, store_word, m_result, m_fwd = w32(), w32(), w32(), w32(), w32()
    byte_enable = Signal(intbv(0)[4:])
    mem_we = bit()
    # ---------------- MEM/WB register ----------------
    w_pc, w_instr, w_result, w_out, w_st_addr, w_st_data = w32(), w32(), w32(), w32(), w32(), w32()
    w_rd = Signal(intbv(0)[5:])
    w_st_be = Signal(intbv(0)[4:])
    w_valid, w_reg_write, w_halt, w_ecall, w_st_we = [bit() for _ in range(5)]
    # ---------------- hazard control ----------------
    stall, flush, stopping, rf_we = bit(), bit(), bit(), bit()

    # ===== IF =====
    @always_comb
    def fetch():
        f_instr.next = text[int(pc[rom_bits + 2:2])]
        f_pc4.next = (pc + 4) & 0xFFFFFFFF

    @always_comb
    def pc_select():
        if redirect:
            next_pc.next = target
        elif stall or stopping:
            next_pc.next = pc
        else:
            next_pc.next = f_pc4

    @always_seq(clk.posedge, reset=rst)
    def pc_register():
        pc.next = next_pc

    @always_seq(clk.posedge, reset=rst)
    def if_id_register():
        if flush or stopping:
            d_valid.next = 0
            d_instr.next = 0x13                        # bubble (nop)
        elif not stall:
            d_valid.next = 1
            d_instr.next = f_instr
            d_pc.next = pc

    # ===== ID =====
    ctrl = control_unit(d_instr, reg_write, mem_write, src_a, src_b_imm, result_src, imm_type,
                        branch, jump, jalr, alu_op, halt, ecall)
    immgen = immediate_generator(d_instr, imm_type, d_imm)

    @always_comb
    def read_select():
        d_rs1.next = 10 if ecall else d_instr[20:15]

    rf = register_file_wt(clk, rf_we, d_rs1, d_rs2, w_rd, w_result, d_rd1, d_rd2)

    @always_seq(clk.posedge, reset=rst)
    def stop_register():                                # an ebreak in ID stops fetching
        if d_valid and halt and not flush:
            stopping.next = 1

    @always_seq(clk.posedge, reset=rst)
    def id_ex_register():
        if flush or stall or not d_valid:
            e_valid.next = 0                            # insert a bubble
            e_reg_write.next = 0
            e_mem_write.next = 0
            e_branch.next = 0
            e_jump.next = 0
            e_jalr.next = 0
            e_halt.next = 0
            e_ecall.next = 0
            e_instr.next = 0x13
        else:
            e_valid.next = 1
            e_reg_write.next = reg_write
            e_mem_write.next = mem_write
            e_branch.next = branch
            e_jump.next = jump
            e_jalr.next = jalr
            e_halt.next = halt
            e_ecall.next = ecall
            e_instr.next = d_instr
        e_pc.next = d_pc
        e_imm.next = d_imm
        e_rd1.next = d_rd1
        e_rd2.next = d_rd2
        e_rs1.next = d_rs1
        e_rs2.next = d_rs2
        e_rd.next = d_rd
        e_f3.next = d_instr[15:12]
        e_src_a.next = src_a
        e_src_b_imm.next = src_b_imm
        e_result_src.next = result_src
        e_alu_op.next = alu_op

    # ===== EX =====
    @always_comb
    def forwarding():
        fwd_a.next = e_rd1
        fwd_b.next = e_rd2
        if hazard_unit:
            if m_valid and m_reg_write and m_rd != 0 and m_rd == e_rs1:
                fwd_a.next = m_fwd                      # from the instruction one ahead (EX/MEM)
            elif w_valid and w_reg_write and w_rd != 0 and w_rd == e_rs1:
                fwd_a.next = w_result                   # from the instruction two ahead (MEM/WB)
            if m_valid and m_reg_write and m_rd != 0 and m_rd == e_rs2:
                fwd_b.next = m_fwd
            elif w_valid and w_reg_write and w_rd != 0 and w_rd == e_rs2:
                fwd_b.next = w_result

    @always_comb
    def operand_muxes():
        if e_src_a == A_PC:
            alu_a.next = e_pc
        elif e_src_a == A_ZERO:
            alu_a.next = 0
        else:
            alu_a.next = fwd_a
        alu_b.next = e_imm if e_src_b_imm else fwd_b

    unit = alu(e_alu_op, alu_a, alu_b, alu_result, zero)
    bru = branch_unit(e_f3, fwd_a, fwd_b, taken)

    @always_comb
    def branch_target():
        if e_jalr:
            target.next = alu_result & 0xFFFFFFFE
        else:
            target.next = (e_pc + e_imm) & 0xFFFFFFFF
        redirect.next = e_valid and (e_jump or e_jalr or (e_branch and taken))

    @always_seq(clk.posedge, reset=rst)
    def ex_mem_register():
        m_valid.next = e_valid
        m_reg_write.next = e_reg_write and e_valid
        m_mem_write.next = e_mem_write and e_valid
        m_halt.next = e_halt and e_valid
        m_ecall.next = e_ecall and e_valid
        m_pc.next = e_pc
        m_instr.next = e_instr
        m_alu.next = alu_result
        m_store.next = fwd_b
        m_pc4.next = (e_pc + 4) & 0xFFFFFFFF
        m_out.next = fwd_a
        m_rd.next = e_rd
        m_f3.next = e_f3
        m_result_src.next = e_result_src

    # ===== MEM =====
    lsu = load_store_unit(m_f3, m_alu, m_store, mem_word, load_value, store_word, byte_enable)
    ram = data_memory(clk, mem_we, byte_enable, m_alu, store_word, mem_word, dmem)

    @always_comb
    def mem_result():
        mem_we.next = m_mem_write
        if m_result_src == R_MEM:
            m_result.next = load_value
        elif m_result_src == R_PC4:
            m_result.next = m_pc4
        else:
            m_result.next = m_alu
        if m_result_src == R_PC4:
            m_fwd.next = m_pc4                          # what can be forwarded from EX/MEM (not a load!)
        else:
            m_fwd.next = m_alu

    @always_seq(clk.posedge, reset=rst)
    def mem_wb_register():
        w_valid.next = m_valid
        w_reg_write.next = m_reg_write
        w_halt.next = m_halt
        w_ecall.next = m_ecall
        w_pc.next = m_pc
        w_instr.next = m_instr
        w_result.next = m_result
        w_out.next = m_out
        w_rd.next = m_rd
        w_st_we.next = m_mem_write                      # store information travels along, for checking only
        w_st_addr.next = m_alu
        w_st_data.next = store_word
        w_st_be.next = byte_enable

    # ===== WB =====
    @always_comb
    def write_back():
        rf_we.next = w_valid and w_reg_write

    # ===== hazard detection =====
    @always_comb
    def hazards():
        if hazard_unit:
            load_use = (e_valid and e_result_src == R_MEM and e_rd != 0 and d_valid
                        and (e_rd == d_rs1 or e_rd == d_rs2))
            stall.next = load_use and not redirect
            flush.next = redirect
        else:
            stall.next = 0
            flush.next = 0

    # ===== probes =====
    p_retire, p_reg_we, p_reg_wa, p_reg_wd = probe.retire, probe.reg_we, probe.reg_wa, probe.reg_wd
    p_mem_we, p_mem_addr, p_mem_wdata, p_mem_be = probe.mem_we, probe.mem_addr, probe.mem_wdata, probe.mem_be
    p_halted, p_out_valid, p_out_value, p_pc, p_instr = probe.halted, probe.out_valid, probe.out_value, probe.pc, probe.instr
    s_pc0, s_pc1, s_pc2, s_pc3, s_pc4 = probe.stage_pc
    s_v0, s_v1, s_v2, s_v3, s_v4 = probe.stage_valid
    p_stall, p_flush = probe.stall, probe.flush

    @always_comb
    def probes():
        p_retire.next = w_valid
        p_reg_we.next = w_valid and w_reg_write and w_rd != 0
        p_reg_wa.next = w_rd
        p_reg_wd.next = w_result
        p_mem_we.next = w_valid and w_st_we
        p_mem_addr.next = w_st_addr
        p_mem_wdata.next = w_st_data
        p_mem_be.next = w_st_be
        p_halted.next = w_valid and w_halt
        p_out_valid.next = w_valid and w_ecall
        p_out_value.next = w_out
        p_pc.next = w_pc
        p_instr.next = w_instr
        s_pc0.next = pc
        s_pc1.next = d_pc
        s_pc2.next = e_pc
        s_pc3.next = m_pc
        s_pc4.next = w_pc
        s_v0.next = not stopping
        s_v1.next = d_valid
        s_v2.next = e_valid
        s_v3.next = m_valid
        s_v4.next = w_valid
        p_stall.next = stall
        p_flush.next = flush

    return (fetch, pc_select, pc_register, if_id_register, ctrl, immgen, read_select, rf, stop_register,
            id_ex_register, forwarding, operand_muxes, unit, bru, branch_target, ex_mem_register, lsu, ram,
            mem_result, mem_wb_register, write_back, hazards, probes)


from rviss import RV32ISS

NOP = 0x00000013


@block
def tb_pipe_lockstep(program, report, hazard_unit=True, max_cycles=100_000, rom_bits=8, record_stages=False):
    """run the pipeline and the ISS side by side; compare every instruction when it RETIRES (WB stage).
       nops are skipped on both sides (the pipeline without a hazard unit executes the nops after a branch)"""
    clk = Signal(bool(0))
    rst = ResetSignal(1, active=1, isasync=False)
    probe = PipeProbe()
    dmem = make_dmem(program['data'])
    dut = cpu_pipelined(clk, rst, rom_tuple(program['text'], rom_bits), dmem, probe, rom_bits, hazard_unit)
    iss = RV32ISS(program)
    report.update(cycles=0, retired=0, stalls=0, flushes=0, mismatches=[], output=[], iss=iss, stages=[])

    @always(delay(5))
    def clock():
        clk.next = not clk

    @instance
    def check():
        yield clk.negedge
        rst.next = 0
        yield delay(1)
        while True:
            report['cycles'] += 1
            report['stalls'] += int(probe.stall)
            report['flushes'] += int(probe.flush)
            if record_stages:
                report['stages'].append([int(p) if v else None for p, v in zip(probe.stage_pc, probe.stage_valid)])
            if probe.retire and int(probe.instr) != NOP:
                report['retired'] += 1
                while iss.mem.load(iss.pc, 4) == NOP:            # the ISS skips nops too
                    iss.step()
                if int(probe.pc) != iss.pc:
                    report['mismatches'].append((report['cycles'], 'pc', hex(int(probe.pc)), hex(iss.pc)))
                if probe.out_valid:
                    v = int(probe.out_value)
                    report['output'].append(v - (1 << 32) if v >> 31 else v)
                iss.step()
                hw_write = (int(probe.reg_wa), int(probe.reg_wd)) if probe.reg_we else None
                if hw_write != iss.last_write:
                    report['mismatches'].append((report['cycles'], 'reg', hw_write, iss.last_write))
                if probe.mem_we:
                    address, be, data = int(probe.mem_addr), int(probe.mem_be), int(probe.mem_wdata)
                    size = {1: 1, 2: 1, 4: 1, 8: 1, 3: 2, 12: 2, 15: 4}[be]
                    hw_store = (address, (data >> (8 * (address & 3))) & ((1 << 8 * size) - 1), size)
                else:
                    hw_store = None
                if hw_store != iss.last_store:
                    report['mismatches'].append((report['cycles'], 'store', hw_store, iss.last_store))
                if bool(probe.halted) != iss.halted:
                    report['mismatches'].append((report['cycles'], 'halt', bool(probe.halted), iss.halted))
            if probe.halted or report['mismatches'] or report['cycles'] >= max_cycles:
                report['dmem_values'] = [int(w) for w in dmem]
                raise StopSimulation
            yield clk.negedge
    return dut, clock, check


from rvasm import tokenize, expand_pseudo, INSTRUCTIONS


def regs_used(op, args):
    """(destination, [sources]) register names of one real instruction"""
    fmt = INSTRUCTIONS[op][0] if op in INSTRUCTIONS else None
    if op in ('ecall', 'ebreak'):
        return None, (['a0', 'a7'] if op == 'ecall' else [])
    if fmt == 'R':
        return args[0], [args[1], args[2]]
    if fmt == 'I' and (INSTRUCTIONS[op][1] == 0x03 or op == 'jalr'):
        return args[0], [args[1].split('(')[1].rstrip(')')]
    if fmt == 'I':
        return args[0], [args[1]]
    if fmt == 'S':
        return None, [args[0], args[1].split('(')[1].rstrip(')')]
    if fmt == 'B':
        return None, [args[0], args[1]]
    if fmt in ('U', 'J'):
        return (args[0] if len(args) > 1 or fmt == 'U' else 'ra'), []
    return None, []


def insert_nops(source, distance=3, branch_slots=2):
    """software hazard avoidance for the pipeline WITHOUT a hazard unit:
       - a result can be read only `distance` instructions after it is produced (insert nops in between)
       - the `branch_slots` instructions after a branch or jump are always executed: fill them with nops"""
    from rvasm import reg
    out, recent = [], []                    # recent = destination registers of the last instructions (newest last)
    section = 'text'
    for number, label, op, args in tokenize(source):
        if op in ('.data', '.text'):
            section = op[1:]
        if section == 'data' or op is None or op.startswith('.'):
            out.append((f'{label}: ' if label else '') + (f'{op} {", ".join(args)}' if op else ''))
            continue
        first = True
        for real_op, real_args in expand_pseudo(op, args):
            dest, sources = regs_used(real_op, real_args)
            sources = [reg(s) for s in sources if reg(s) != 0]
            needed = 0
            for back, d in enumerate(reversed(recent)):         # back = 0 for the previous instruction
                if d is not None and d in sources:
                    needed = max(needed, distance - 1 - back)
            prefix = f'{label}: ' if (label and first) else ''
            for _ in range(needed):
                out.append(prefix + 'nop')
                recent.append(None)
                prefix = ''
            out.append(prefix + f'{real_op} {", ".join(real_args)}')
            recent.append(reg(dest) if dest and reg(dest) != 0 else None)
            first = False
            if real_op in ('beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu', 'jal', 'jalr'):
                for _ in range(branch_slots):
                    out.append('nop')
                    recent.append(None)
            recent = recent[-distance:]
    return '\n'.join(out)
