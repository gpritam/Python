"""rv_single - a single-cycle RV32I CPU in MyHDL (written in ARCH 13)."""
from myhdl import block, always, always_comb, always_seq, Signal, intbv


@block
def alu(alu_op, a, b, result, zero):
    """the ALU of notebook 07; alu_op = {funct7[5], funct3}"""
    @always_comb
    def compute():
        shamt = b[5:0]
        if alu_op == 0b0000:
            result.next = (a + b) & 0xFFFFFFFF
        elif alu_op == 0b1000:
            result.next = (a - b) & 0xFFFFFFFF
        elif alu_op == 0b0001:
            result.next = (a << shamt) & 0xFFFFFFFF
        elif alu_op == 0b0010:
            result.next = 1 if a.signed() < b.signed() else 0
        elif alu_op == 0b0011:
            result.next = 1 if a < b else 0
        elif alu_op == 0b0100:
            result.next = a ^ b
        elif alu_op == 0b0101:
            result.next = a >> shamt
        elif alu_op == 0b1101:
            result.next = (a.signed() >> shamt) & 0xFFFFFFFF
        elif alu_op == 0b0110:
            result.next = a | b
        else:
            result.next = a & b

    @always_comb
    def zero_flag():
        zero.next = result == 0
    return compute, zero_flag


@block
def register_file(clk, we, ra1, ra2, wa, wd, rd1, rd2, sp_init=0x2000):
    """32 x 32-bit, 2 read ports, 1 write port, x0 = 0 (notebook 10); sp (x2) starts at sp_init"""
    regs = [Signal(intbv(sp_init if i == 2 else 0)[32:]) for i in range(32)]

    @always(clk.posedge)
    def write():
        if we and wa != 0:
            regs[int(wa)].next = wd

    @always_comb
    def read():
        rd1.next = 0 if ra1 == 0 else regs[int(ra1)]
        rd2.next = 0 if ra2 == 0 else regs[int(ra2)]
    return write, read


# control signal codes
A_RS1, A_PC, A_ZERO = 0, 1, 2                  # ALU input a
R_ALU, R_MEM, R_PC4 = 0, 1, 2                  # value written to rd
IMM_I, IMM_S, IMM_B, IMM_U, IMM_J = 0, 1, 2, 3, 4


@block
def control_unit(instr, reg_write, mem_write, src_a, src_b_imm, result_src, imm_type,
                 branch, jump, jalr, alu_op, halt, ecall):
    """main decoder: opcode (and funct fields) -> control signals"""
    @always_comb
    def decode():
        opcode = instr[7:0]
        f3 = instr[15:12]
        bit30 = instr[30]
        # defaults: do nothing
        reg_write.next = 0
        mem_write.next = 0
        src_a.next = A_RS1
        src_b_imm.next = 0
        result_src.next = R_ALU
        imm_type.next = IMM_I
        branch.next = 0
        jump.next = 0
        jalr.next = 0
        alu_op.next = 0b0000
        halt.next = 0
        ecall.next = 0
        if opcode == 0x33:                       # R-type arithmetic
            reg_write.next = 1
            alu_op.next = (bit30 << 3) | f3
        elif opcode == 0x13:                     # I-type arithmetic
            reg_write.next = 1
            src_b_imm.next = 1
            if f3 == 5:
                alu_op.next = (bit30 << 3) | f3  # srli / srai
            else:
                alu_op.next = f3                 # addi must never become a subtraction
        elif opcode == 0x03:                     # loads
            reg_write.next = 1
            src_b_imm.next = 1
            result_src.next = R_MEM
        elif opcode == 0x23:                     # stores
            mem_write.next = 1
            src_b_imm.next = 1
            imm_type.next = IMM_S
        elif opcode == 0x63:                     # branches
            branch.next = 1
            imm_type.next = IMM_B
        elif opcode == 0x6F:                     # jal
            reg_write.next = 1
            jump.next = 1
            result_src.next = R_PC4
            imm_type.next = IMM_J
        elif opcode == 0x67:                     # jalr
            reg_write.next = 1
            jalr.next = 1
            src_b_imm.next = 1
            result_src.next = R_PC4
        elif opcode == 0x37:                     # lui: 0 + imm
            reg_write.next = 1
            src_a.next = A_ZERO
            src_b_imm.next = 1
            imm_type.next = IMM_U
        elif opcode == 0x17:                     # auipc: pc + imm
            reg_write.next = 1
            src_a.next = A_PC
            src_b_imm.next = 1
            imm_type.next = IMM_U
        elif opcode == 0x73:                     # ecall / ebreak
            if instr[20]:
                halt.next = 1
            else:
                ecall.next = 1
        else:                                    # illegal instruction: stop
            halt.next = 1
    return decode


@block
def immediate_generator(instr, imm_type, imm):
    """reassemble and sign-extend the immediate (formats of notebook 11)"""
    @always_comb
    def generate():
        if imm_type == IMM_I:
            if instr[31]:
                imm.next = instr[32:20] | 0xFFFFF000
            else:
                imm.next = instr[32:20]
        elif imm_type == IMM_S:
            if instr[31]:
                imm.next = (instr[32:25] << 5) | instr[12:7] | 0xFFFFF000
            else:
                imm.next = (instr[32:25] << 5) | instr[12:7]
        elif imm_type == IMM_B:
            if instr[31]:
                imm.next = (instr[8:7] << 11) | (instr[31:25] << 5) | (instr[12:8] << 1) | 0xFFFFF000
            else:
                imm.next = (instr[8:7] << 11) | (instr[31:25] << 5) | (instr[12:8] << 1)
        elif imm_type == IMM_U:
            imm.next = instr[32:12] << 12
        else:
            if instr[31]:
                imm.next = (instr[20:12] << 12) | (instr[21:20] << 11) | (instr[31:21] << 1) | 0xFFF00000
            else:
                imm.next = (instr[20:12] << 12) | (instr[21:20] << 11) | (instr[31:21] << 1)
    return generate


@block
def branch_unit(f3, a, b, taken):
    @always_comb
    def compare():
        if f3 == 0:
            taken.next = a == b
        elif f3 == 1:
            taken.next = a != b
        elif f3 == 4:
            taken.next = a.signed() < b.signed()
        elif f3 == 5:
            taken.next = a.signed() >= b.signed()
        elif f3 == 6:
            taken.next = a < b
        else:
            taken.next = a >= b
    return compare


@block
def load_store_unit(f3, address, store_value, word_in, load_value, store_word, byte_enable):
    """align loads (with sign or zero extension) and stores (with byte enables) inside a word"""
    @always_comb
    def align():
        offset = address[2:0]
        shifted = word_in >> (8 * offset)
        if f3 == 0:                                       # lb: sign-extend bit 7
            if shifted[7]:
                load_value.next = shifted[8:0] | 0xFFFFFF00
            else:
                load_value.next = shifted[8:0]
        elif f3 == 1:                                     # lh: sign-extend bit 15
            if shifted[15]:
                load_value.next = shifted[16:0] | 0xFFFF0000
            else:
                load_value.next = shifted[16:0]
        elif f3 == 4:                                     # lbu
            load_value.next = shifted[8:0]
        elif f3 == 5:                                     # lhu
            load_value.next = shifted[16:0]
        else:                                             # lw
            load_value.next = word_in
        store_word.next = (store_value << (8 * offset)) & 0xFFFFFFFF
        if f3 == 0:
            byte_enable.next = (1 << offset) & 0xF
        elif f3 == 1:
            byte_enable.next = (3 << offset) & 0xF
        else:
            byte_enable.next = 0xF
    return align


@block
def data_memory(clk, we, byte_enable, address, wdata, rdata, mem):
    """word-organised data RAM for addresses 0x1000 - 0x1FFF (mem is a list of 1024 word signals)"""
    @always(clk.posedge)
    def write():
        if we:
            mask = intbv(0)[32:]                           # 0xFF in every enabled byte
            for i in range(4):
                if byte_enable[i]:
                    mask[8 * i + 8:8 * i] = 0xFF
            mem[int(address[12:2])].next = (mem[int(address[12:2])] & ~mask) | (wdata & mask)

    @always_comb
    def read():
        rdata.next = mem[int(address[12:2])]
    return write, read


class Probe:
    """signals that show what the CPU does in the current cycle (for testbenches and waveforms)"""
    def __init__(self):
        self.pc = Signal(intbv(0)[32:])
        self.instr = Signal(intbv(0)[32:])
        self.reg_we = Signal(bool(0))
        self.reg_wa = Signal(intbv(0)[5:])
        self.reg_wd = Signal(intbv(0)[32:])
        self.mem_we = Signal(bool(0))
        self.mem_addr = Signal(intbv(0)[32:])
        self.mem_wdata = Signal(intbv(0)[32:])
        self.mem_be = Signal(intbv(0)[4:])
        self.halted = Signal(bool(0))
        self.out_valid = Signal(bool(0))
        self.out_value = Signal(intbv(0)[32:])


@block
def cpu_single_cycle(clk, rst, text, dmem, probe, rom_bits=8):
    """single-cycle RV32I: text = tuple of instruction words, dmem = list of 1024 data word signals"""
    w32 = lambda: Signal(intbv(0)[32:])
    pc, next_pc, pc_plus4, instr, imm = w32(), w32(), w32(), w32(), w32()
    rd1, rd2, src_a_val, src_b_val, alu_result, mem_word = w32(), w32(), w32(), w32(), w32(), w32()
    load_value, store_word, result = w32(), w32(), w32()
    ra1 = Signal(intbv(0)[5:])
    byte_enable = Signal(intbv(0)[4:])
    reg_write, mem_write, src_b_imm, branch, jump, jalr, halt, ecall, zero, taken = [Signal(bool(0)) for _ in range(10)]
    src_a, result_src = Signal(intbv(0)[2:]), Signal(intbv(0)[2:])
    imm_type = Signal(intbv(0)[3:])
    alu_op = Signal(intbv(0)[4:])
    reg_we, mem_we = Signal(bool(0)), Signal(bool(0))
    rs2, rd, f3 = instr(25, 20), instr(12, 7), instr(15, 12)       # fields are just wires

    # ---- instruction fetch ----
    @always_seq(clk.posedge, reset=rst)
    def pc_register():
        pc.next = next_pc

    @always_comb
    def fetch():
        instr.next = text[int(pc[rom_bits + 2:2])]
        pc_plus4.next = (pc + 4) & 0xFFFFFFFF

    # ---- decode, register read, immediate ----
    ctrl = control_unit(instr, reg_write, mem_write, src_a, src_b_imm, result_src, imm_type,
                        branch, jump, jalr, alu_op, halt, ecall)
    immgen = immediate_generator(instr, imm_type, imm)

    @always_comb
    def read_select():
        ra1.next = 10 if ecall else instr[20:15]                 # ecall reads a0 to "print" it

    rf = register_file(clk, reg_we, ra1, rs2, rd, result, rd1, rd2)

    # ---- execute ----
    @always_comb
    def operand_muxes():
        if src_a == A_PC:
            src_a_val.next = pc
        elif src_a == A_ZERO:
            src_a_val.next = 0
        else:
            src_a_val.next = rd1
        src_b_val.next = imm if src_b_imm else rd2

    unit = alu(alu_op, src_a_val, src_b_val, alu_result, zero)
    bru = branch_unit(f3, rd1, rd2, taken)

    # ---- memory ----
    lsu = load_store_unit(f3, alu_result, rd2, mem_word, load_value, store_word, byte_enable)
    ram = data_memory(clk, mem_we, byte_enable, alu_result, store_word, mem_word, dmem)

    # ---- write back and next pc ----
    @always_comb
    def write_back():
        if result_src == R_MEM:
            result.next = load_value
        elif result_src == R_PC4:
            result.next = pc_plus4
        else:
            result.next = alu_result
        reg_we.next = reg_write and not halt
        mem_we.next = mem_write and not halt

    @always_comb
    def next_pc_logic():
        if halt:
            next_pc.next = pc                                     # stay on ebreak
        elif jalr:
            next_pc.next = alu_result & 0xFFFFFFFE
        elif jump or (branch and taken):
            next_pc.next = (pc + imm) & 0xFFFFFFFF
        else:
            next_pc.next = pc_plus4

    # probe signals as local names (the Verilog converter does not accept probe.pc.next)
    p_pc, p_instr, p_reg_we, p_reg_wa, p_reg_wd = probe.pc, probe.instr, probe.reg_we, probe.reg_wa, probe.reg_wd
    p_mem_we, p_mem_addr, p_mem_wdata, p_mem_be = probe.mem_we, probe.mem_addr, probe.mem_wdata, probe.mem_be
    p_halted, p_out_valid, p_out_value = probe.halted, probe.out_valid, probe.out_value

    @always_comb
    def probes():
        p_pc.next = pc
        p_instr.next = instr
        p_reg_we.next = reg_we and rd != 0
        p_reg_wa.next = rd
        p_reg_wd.next = result
        p_mem_we.next = mem_we
        p_mem_addr.next = alu_result
        p_mem_wdata.next = store_word
        p_mem_be.next = byte_enable
        p_halted.next = halt
        p_out_valid.next = ecall
        p_out_value.next = rd1

    return (pc_register, fetch, ctrl, immgen, read_select, rf, operand_muxes, unit, bru,
            lsu, ram, write_back, next_pc_logic, probes)


def rom_tuple(words, rom_bits=8):
    """instruction ROM contents: a tuple of 2**rom_bits words"""
    if len(words) > 2 ** rom_bits:
        raise ValueError(f'program has {len(words)} words, ROM holds {2 ** rom_bits}')
    return tuple(list(words) + [0] * (2 ** rom_bits - len(words)))


def make_dmem(data_words, depth=1024):
    """data RAM contents for 0x1000 - 0x1FFF as a list of signals"""
    return [Signal(intbv(data_words[i] if i < len(data_words) else 0)[32:]) for i in range(depth)]


from myhdl import instance, delay, StopSimulation, ResetSignal
from rviss import RV32ISS


@block
def tb_lockstep(cpu_block, program, report, max_cycles=200_000, rom_bits=8):
    """run cpu_block and the ISS side by side; after every instruction compare pc, register write, store, output"""
    clk = Signal(bool(0))
    rst = ResetSignal(1, active=1, isasync=False)
    probe = Probe()
    dmem = make_dmem(program['data'])
    dut = cpu_block(clk, rst, rom_tuple(program['text'], rom_bits), dmem, probe, rom_bits)
    iss = RV32ISS(program)
    report.update(cycles=0, mismatches=[], output=[], iss=iss)

    @always(delay(5))
    def clock():
        clk.next = not clk

    @instance
    def check():
        yield clk.negedge                                      # the first rising edge applied the reset: pc = 0
        rst.next = 0
        yield delay(1)
        while True:                                            # here: the current instruction's signals are stable
            cycle = report['cycles']
            if int(probe.pc) != iss.pc:
                report['mismatches'].append((cycle, 'pc', hex(int(probe.pc)), hex(iss.pc)))
            if probe.out_valid:
                report['output'].append(int(probe.out_value) - (1 << 32) * (int(probe.out_value) >> 31))
            iss.step()
            hw_write = (int(probe.reg_wa), int(probe.reg_wd)) if probe.reg_we else None
            if hw_write != iss.last_write:
                report['mismatches'].append((cycle, 'reg', hw_write, iss.last_write))
            if probe.mem_we:
                address, be, data = int(probe.mem_addr), int(probe.mem_be), int(probe.mem_wdata)
                size = {1: 1, 2: 1, 4: 1, 8: 1, 3: 2, 12: 2, 15: 4}[be]
                hw_store = (address, (data >> (8 * (address & 3))) & ((1 << 8 * size) - 1), size)
            else:
                hw_store = None
            if hw_store != iss.last_store:
                report['mismatches'].append((cycle, 'store', hw_store, iss.last_store))
            report['cycles'] = cycle + 1
            if bool(probe.halted) != iss.halted:
                report['mismatches'].append((cycle, 'halt', bool(probe.halted), iss.halted))
            if iss.halted or probe.halted or report['mismatches'] or cycle + 1 >= max_cycles:
                report['dmem_values'] = [int(word) for word in dmem]    # MyHDL resets signals when the run ends
                raise StopSimulation
            yield clk.negedge                                  # one rising edge: the instruction is committed
    return dut, clock, check
