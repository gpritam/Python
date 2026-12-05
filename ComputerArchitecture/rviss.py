"""rviss - an RV32I instruction-set simulator, the golden model of the course (written in ARCH 12)."""
from rvasm import bits, sext, imm_i, imm_s, imm_b, imm_u, imm_j, ABI_NAMES, disassemble

MASK32 = 0xFFFF_FFFF


class Memory:
    """byte-addressed little-endian memory of a given size, starting at address 0"""

    def __init__(self, size=0x2000):
        self.data = bytearray(size)

    def check(self, address, n_bytes):
        if address % n_bytes:
            raise RuntimeError(f'misaligned {n_bytes}-byte access at {address:#x}')
        if not 0 <= address <= len(self.data) - n_bytes:
            raise RuntimeError(f'access outside memory at {address:#x}')

    def load(self, address, n_bytes, signed=False):
        self.check(address, n_bytes)
        return int.from_bytes(self.data[address:address + n_bytes], 'little', signed=signed) & MASK32

    def store(self, address, value, n_bytes):
        self.check(address, n_bytes)
        self.data[address:address + n_bytes] = (value & ((1 << 8 * n_bytes) - 1)).to_bytes(n_bytes, 'little')

    def load_words(self, address, words):
        for i, w in enumerate(words):
            self.store(address + 4 * i, w, 4)


class RV32ISS:
    """executes RV32I programs one instruction at a time"""

    def __init__(self, program=None, mem_size=0x2000, stack_top=None):
        self.mem = Memory(mem_size)
        self.x = [0] * 32
        self.pc = 0
        self.halted = False
        self.instret = 0                                   # instructions retired (executed)
        self.counts = {'alu': 0, 'load': 0, 'store': 0, 'branch': 0, 'taken': 0, 'jump': 0, 'other': 0}
        self.output = []                                   # values "printed" with ecall
        self.last_write = None                             # (rd, value) of the last instruction, for lock-step tests
        self.last_store = None                             # (address, value, n_bytes)
        self.x[2] = stack_top if stack_top is not None else mem_size    # sp starts at the top of memory
        if program is not None:
            self.mem.load_words(0x0000, program['text'])
            self.mem.load_words(0x1000, program['data'])

    def write_reg(self, rd, value):
        if rd != 0:                                        # x0 stays 0
            self.x[rd] = value & MASK32
            self.last_write = (rd, value & MASK32)

    def step(self):
        if self.halted:
            return
        w = self.mem.load(self.pc, 4)                      # fetch
        op, rd, f3 = bits(w, 6, 0), bits(w, 11, 7), bits(w, 14, 12)    # decode
        rs1, rs2, f7 = bits(w, 19, 15), bits(w, 24, 20), bits(w, 31, 25)
        a, b = self.x[rs1], self.x[rs2]
        sa, sb = sext(a, 32), sext(b, 32)
        next_pc = (self.pc + 4) & MASK32
        self.last_write = self.last_store = None

        if op == 0x33 or op == 0x13:                       # register or immediate arithmetic
            if op == 0x13:
                b = imm_i(w) & MASK32
                sb = sext(b, 32)
                sub_or_sra = (f3 == 5 and f7 == 0x20)      # only srai uses funct7 among immediates
            else:
                sub_or_sra = f7 == 0x20
            shamt = b & 0x1F
            if f3 == 0:   r = a - b if sub_or_sra else a + b
            elif f3 == 1: r = a << shamt
            elif f3 == 2: r = int(sa < sb)
            elif f3 == 3: r = int(a < b)
            elif f3 == 4: r = a ^ b
            elif f3 == 5: r = (sa >> shamt) if sub_or_sra else (a >> shamt)
            elif f3 == 6: r = a | b
            else:         r = a & b
            self.write_reg(rd, r)
            self.counts['alu'] += 1
        elif op == 0x37:                                   # lui
            self.write_reg(rd, imm_u(w) << 12)
            self.counts['alu'] += 1
        elif op == 0x17:                                   # auipc
            self.write_reg(rd, self.pc + (imm_u(w) << 12))
            self.counts['alu'] += 1
        elif op == 0x03:                                   # loads
            address = (a + imm_i(w)) & MASK32
            size = {0: 1, 1: 2, 2: 4, 4: 1, 5: 2}[f3]
            self.write_reg(rd, self.mem.load(address, size, signed=f3 in (0, 1)))
            self.counts['load'] += 1
        elif op == 0x23:                                   # stores
            address = (a + imm_s(w)) & MASK32
            size = {0: 1, 1: 2, 2: 4}[f3]
            self.mem.store(address, b, size)
            self.last_store = (address, b & ((1 << 8 * size) - 1), size)
            self.counts['store'] += 1
        elif op == 0x63:                                   # branches
            taken = {0: a == b, 1: a != b, 4: sa < sb, 5: sa >= sb, 6: a < b, 7: a >= b}[f3]
            if taken:
                next_pc = (self.pc + imm_b(w)) & MASK32
                self.counts['taken'] += 1
            self.counts['branch'] += 1
        elif op == 0x6F:                                   # jal
            self.write_reg(rd, self.pc + 4)
            next_pc = (self.pc + imm_j(w)) & MASK32
            self.counts['jump'] += 1
        elif op == 0x67:                                   # jalr
            target = (a + imm_i(w)) & ~1 & MASK32
            self.write_reg(rd, self.pc + 4)
            next_pc = target
            self.counts['jump'] += 1
        elif op == 0x73:                                   # ecall / ebreak
            self.counts['other'] += 1
            if bits(w, 31, 20) == 1:                       # ebreak: stop
                self.halted = True
                self.instret += 1
                return
            if self.x[17] == 1:                            # ecall with a7 = 1: print the integer in a0
                self.output.append(sext(self.x[10], 32))
            else:
                raise RuntimeError(f'unsupported ecall a7={self.x[17]} at pc={self.pc:#x}')
        else:
            raise RuntimeError(f'illegal instruction {w:#010x} at pc={self.pc:#x}')

        self.pc = next_pc
        self.instret += 1

    def run(self, max_steps=1_000_000):
        while not self.halted:
            if self.instret >= max_steps:
                raise RuntimeError(f'no ebreak after {max_steps} instructions - infinite loop?')
            self.step()
        return self

    def trace(self, n_steps=20):
        """execute up to n_steps instructions, printing each one and the register it writes"""
        for _ in range(n_steps):
            if self.halted:
                break
            pc, w = self.pc, self.mem.load(self.pc, 4)
            self.step()
            change = ''
            if self.last_write:
                rd, v = self.last_write
                change = f'{ABI_NAMES[rd]} = {sext(v, 32)}'
            elif self.last_store:
                address, v, n = self.last_store
                change = f'mem[{address:#x}] = {sext(v, 8 * n)}'
            print(f'{pc:08x}: {w:08x}  {disassemble(w, pc):28s} {change}')

    def reg(self, name):
        """value of a register by ABI name, as a signed integer"""
        return sext(self.x[ABI_NAMES.index(name)], 32)

    def words(self, address, n, signed=True):
        return [sext(self.mem.load(address + 4 * i, 4), 32) if signed else self.mem.load(address + 4 * i, 4)
                for i in range(n)]
