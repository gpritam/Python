"""rvasm - a small RV32I assembler and disassembler (written in ARCH 11)."""

# ---------- registers ----------
ABI_NAMES = ['zero', 'ra', 'sp', 'gp', 'tp', 't0', 't1', 't2', 's0', 's1',
             'a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7',
             's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11',
             't3', 't4', 't5', 't6']
REG_NUMBER = {name: i for i, name in enumerate(ABI_NAMES)}
REG_NUMBER.update({f'x{i}': i for i in range(32)})
REG_NUMBER['fp'] = 8                       # frame pointer = s0


def reg(name):
    name = name.strip().lower()
    if name not in REG_NUMBER:
        raise ValueError(f'unknown register {name!r}')
    return REG_NUMBER[name]


# ---------- opcode tables: mnemonic -> (format, opcode, funct3, funct7) ----------
INSTRUCTIONS = {
    'lui':   ('U', 0x37, None, None), 'auipc': ('U', 0x17, None, None),
    'jal':   ('J', 0x6F, None, None), 'jalr':  ('I', 0x67, 0, None),
    'beq':   ('B', 0x63, 0, None), 'bne':  ('B', 0x63, 1, None),
    'blt':   ('B', 0x63, 4, None), 'bge':  ('B', 0x63, 5, None),
    'bltu':  ('B', 0x63, 6, None), 'bgeu': ('B', 0x63, 7, None),
    'lb':    ('I', 0x03, 0, None), 'lh':   ('I', 0x03, 1, None), 'lw': ('I', 0x03, 2, None),
    'lbu':   ('I', 0x03, 4, None), 'lhu':  ('I', 0x03, 5, None),
    'sb':    ('S', 0x23, 0, None), 'sh':   ('S', 0x23, 1, None), 'sw': ('S', 0x23, 2, None),
    'addi':  ('I', 0x13, 0, None), 'slti': ('I', 0x13, 2, None), 'sltiu': ('I', 0x13, 3, None),
    'xori':  ('I', 0x13, 4, None), 'ori':  ('I', 0x13, 6, None), 'andi':  ('I', 0x13, 7, None),
    'slli':  ('I', 0x13, 1, 0x00), 'srli': ('I', 0x13, 5, 0x00), 'srai':  ('I', 0x13, 5, 0x20),
    'add':   ('R', 0x33, 0, 0x00), 'sub':  ('R', 0x33, 0, 0x20), 'sll': ('R', 0x33, 1, 0x00),
    'slt':   ('R', 0x33, 2, 0x00), 'sltu': ('R', 0x33, 3, 0x00), 'xor': ('R', 0x33, 4, 0x00),
    'srl':   ('R', 0x33, 5, 0x00), 'sra':  ('R', 0x33, 5, 0x20), 'or':  ('R', 0x33, 6, 0x00),
    'and':   ('R', 0x33, 7, 0x00),
    'ecall': ('I', 0x73, 0, None), 'ebreak': ('I', 0x73, 0, None),
}


# ---------- encoding: fields -> 32-bit word ----------
def check_range(value, bits, signed=True, what='immediate'):
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    if not lo <= value <= hi:
        raise ValueError(f'{what} {value} does not fit in {bits} bits')


def enc_r(opcode, rd, f3, rs1, rs2, f7):
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opcode


def enc_i(opcode, rd, f3, rs1, imm):
    check_range(imm, 12)
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | opcode


def enc_s(opcode, f3, rs1, rs2, imm):
    check_range(imm, 12)
    imm &= 0xFFF
    return ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 0x1F) << 7) | opcode


def enc_b(opcode, f3, rs1, rs2, offset):
    check_range(offset, 13, what='branch offset')
    if offset % 2:
        raise ValueError(f'branch offset {offset} is odd')
    imm = offset & 0x1FFF
    return (((imm >> 12) & 1) << 31) | (((imm >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) \
        | (f3 << 12) | (((imm >> 1) & 0xF) << 8) | (((imm >> 11) & 1) << 7) | opcode


def enc_u(opcode, rd, imm20):
    check_range(imm20, 20, signed=False, what='upper immediate')
    return (imm20 << 12) | (rd << 7) | opcode


def enc_j(opcode, rd, offset):
    check_range(offset, 21, what='jump offset')
    imm = offset & 0x1FFFFF
    return (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3FF) << 21) | (((imm >> 11) & 1) << 20) \
        | (((imm >> 12) & 0xFF) << 12) | (rd << 7) | opcode


# ---------- decoding: 32-bit word -> fields ----------
def bits(word, hi, lo):
    """bits hi..lo of word (both included), as in the RISC-V manual"""
    return (word >> lo) & ((1 << (hi - lo + 1)) - 1)


def sext(value, n_bits):
    """sign-extend an n-bit value"""
    return value - (1 << n_bits) if value >> (n_bits - 1) else value


def imm_i(w): return sext(bits(w, 31, 20), 12)
def imm_s(w): return sext((bits(w, 31, 25) << 5) | bits(w, 11, 7), 12)
def imm_b(w): return sext((bits(w, 31, 31) << 12) | (bits(w, 7, 7) << 11) | (bits(w, 30, 25) << 5) | (bits(w, 11, 8) << 1), 13)
def imm_u(w): return bits(w, 31, 12)
def imm_j(w): return sext((bits(w, 31, 31) << 20) | (bits(w, 19, 12) << 12) | (bits(w, 20, 20) << 11) | (bits(w, 30, 21) << 1), 21)


def decode(w):
    """split an instruction word into a dict of named fields"""
    return {'opcode': bits(w, 6, 0), 'rd': bits(w, 11, 7), 'funct3': bits(w, 14, 12),
            'rs1': bits(w, 19, 15), 'rs2': bits(w, 24, 20), 'funct7': bits(w, 31, 25)}


def disassemble(w, pc=0):
    f = decode(w)
    op, f3, f7 = f['opcode'], f['funct3'], f['funct7']
    rd, rs1, rs2 = (ABI_NAMES[f[k]] for k in ('rd', 'rs1', 'rs2'))
    for name, (fmt, opc, fn3, fn7) in INSTRUCTIONS.items():
        if opc != op or (fn3 is not None and fn3 != f3):
            continue
        if fmt == 'R' and fn7 != f7:
            continue
        if name in ('slli', 'srli', 'srai') and fn7 != f7:
            continue
        if op == 0x73:
            return 'ecall' if bits(w, 31, 20) == 0 else 'ebreak'
        if fmt == 'R':
            return f'{name} {rd}, {rs1}, {rs2}'
        if fmt == 'I' and op == 0x03:
            return f'{name} {rd}, {imm_i(w)}({rs1})'
        if name == 'jalr':
            return f'{name} {rd}, {imm_i(w)}({rs1})'
        if name in ('slli', 'srli', 'srai'):
            return f'{name} {rd}, {rs1}, {bits(w, 24, 20)}'
        if fmt == 'I':
            return f'{name} {rd}, {rs1}, {imm_i(w)}'
        if fmt == 'S':
            return f'{name} {rs2}, {imm_s(w)}({rs1})'
        if fmt == 'B':
            return f'{name} {rs1}, {rs2}, {pc + imm_b(w):#x}'
        if fmt == 'U':
            return f'{name} {rd}, {imm_u(w):#x}'
        if fmt == 'J':
            return f'{name} {rd}, {pc + imm_j(w):#x}'
    return f'.word {w:#010x}   # unknown'


# ---------- the two-pass assembler ----------
import re

TEXT_BASE, DATA_BASE = 0x0000_0000, 0x0000_1000
MEM_OPERAND = re.compile(r'^(-?\w+)\((\w+)\)$')          # e.g. 8(sp) or -4(t0)


def parse_int(text):
    return int(text.strip(), 0)                          # accepts 42, -7, 0x1F, 0b101


def split_li(value):
    """split a 32-bit constant into (upper 20 bits for lui, signed lower 12 bits for addi)"""
    value &= 0xFFFF_FFFF
    upper = ((value + 0x800) >> 12) & 0xFFFFF
    lower = sext(value & 0xFFF, 12)
    return upper, lower


def expand_pseudo(op, args):
    """translate pseudo-instructions into real ones; returns a list of (op, args)"""
    if op == 'nop':  return [('addi', ['x0', 'x0', '0'])]
    if op == 'mv':   return [('addi', [args[0], args[1], '0'])]
    if op == 'not':  return [('xori', [args[0], args[1], '-1'])]
    if op == 'neg':  return [('sub', [args[0], 'x0', args[1]])]
    if op == 'j':    return [('jal', ['x0', args[0]])]
    if op == 'jr':   return [('jalr', ['x0', f'0({args[0]})'])]
    if op == 'ret':  return [('jalr', ['x0', '0(ra)'])]
    if op == 'call': return [('jal', ['ra', args[0]])]
    if op == 'beqz': return [('beq', [args[0], 'x0', args[1]])]
    if op == 'bnez': return [('bne', [args[0], 'x0', args[1]])]
    if op == 'bgt':  return [('blt', [args[1], args[0], args[2]])]
    if op == 'ble':  return [('bge', [args[1], args[0], args[2]])]
    if op == 'bgtu': return [('bltu', [args[1], args[0], args[2]])]
    if op == 'bleu': return [('bgeu', [args[1], args[0], args[2]])]
    if op == 'li':
        value = parse_int(args[1])
        if -2048 <= value <= 2047:
            return [('addi', [args[0], 'x0', str(value)])]
        upper, lower = split_li(value)
        return [('lui', [args[0], str(upper)]), ('addi', [args[0], args[0], str(lower)])]
    if op == 'la':                                         # load address of a label: always 2 words
        return [('lui', [args[0], f'%hi({args[1]})']), ('addi', [args[0], args[0], f'%lo({args[1]})'])]
    return [(op, args)]


def tokenize(source):
    """yield (line_number, label or None, op or None, args) for each source line"""
    for number, line in enumerate(source.splitlines(), start=1):
        line = line.split('#')[0].strip()
        label = None
        if ':' in line:
            label, line = (part.strip() for part in line.split(':', 1))
        if not line:
            yield number, label, None, []
            continue
        parts = line.split(None, 1)
        op = parts[0].lower()
        args = [a.strip() for a in parts[1].split(',')] if len(parts) > 1 else []
        yield number, label, op, args


def assemble(source):
    """assemble RV32I source text; returns dict with 'text' and 'data' word lists, 'symbols' and 'listing'"""
    # ----- pass 1: assign an address to every label -----
    symbols, items = {}, []
    section, pc = 'text', {'text': TEXT_BASE, 'data': DATA_BASE}
    for number, label, op, args in tokenize(source):
        if label:
            if label in symbols:
                raise ValueError(f'line {number}: label {label!r} defined twice')
            symbols[label] = pc[section]
        if op is None:
            continue
        if op in ('.text', '.data'):
            section = op[1:]
        elif op == '.word':
            for a in args:
                items.append((number, section, pc[section], '.word', [a]))
                pc[section] += 4
        elif op == '.space':
            n_words = (parse_int(args[0]) + 3) // 4
            for _ in range(n_words):
                items.append((number, section, pc[section], '.word', ['0']))
                pc[section] += 4
        else:
            for real_op, real_args in expand_pseudo(op, args):
                items.append((number, section, pc[section], real_op, real_args))
                pc[section] += 4

    # ----- pass 2: encode -----
    def value_of(text):
        text = text.strip()
        m = re.match(r'^%(hi|lo)\((\w+)\)$', text)
        if m:
            upper, lower = split_li(symbols[m.group(2)])
            return upper if m.group(1) == 'hi' else lower
        if text in symbols:
            return symbols[text]
        try:
            return parse_int(text)
        except ValueError:
            raise ValueError(f'unknown label or bad number {text!r}') from None

    out = {'text': [], 'data': [], 'symbols': symbols, 'listing': []}
    lines = source.splitlines()
    for number, section, address, op, args in items:
        try:
            if op == '.word':
                word = value_of(args[0]) & 0xFFFF_FFFF
            else:
                word = encode(op, args, address, value_of)
        except (ValueError, KeyError, IndexError) as error:
            raise ValueError(f'line {number}: {lines[number - 1].strip()!r}: {error}') from None
        out[section].append(word)
        out['listing'].append((address, word, lines[number - 1].split('#')[0].strip()))
    return out


def encode(op, args, address, value_of):
    if op not in INSTRUCTIONS:
        raise ValueError(f'unknown instruction {op!r}')
    fmt, opcode, f3, f7 = INSTRUCTIONS[op]
    if op in ('ecall', 'ebreak'):
        return enc_i(opcode, 0, 0, 0, 0 if op == 'ecall' else 1)
    if fmt == 'R':
        return enc_r(opcode, reg(args[0]), f3, reg(args[1]), reg(args[2]), f7)
    if fmt == 'I' and (opcode == 0x03 or op == 'jalr'):        # lw rd, imm(rs1)
        m = MEM_OPERAND.match(args[1].replace(' ', ''))
        if not m:
            raise ValueError(f'expected imm(reg), got {args[1]!r}')
        return enc_i(opcode, reg(args[0]), f3, reg(m.group(2)), value_of(m.group(1)))
    if op in ('slli', 'srli', 'srai'):
        shamt = value_of(args[2])
        check_range(shamt, 5, signed=False, what='shift amount')
        return enc_i(opcode, reg(args[0]), f3, reg(args[1]), (f7 << 5) | shamt)
    if fmt == 'I':
        return enc_i(opcode, reg(args[0]), f3, reg(args[1]), value_of(args[2]))
    if fmt == 'S':                                             # sw rs2, imm(rs1)
        m = MEM_OPERAND.match(args[1].replace(' ', ''))
        if not m:
            raise ValueError(f'expected imm(reg), got {args[1]!r}')
        return enc_s(opcode, f3, reg(m.group(2)), reg(args[0]), value_of(m.group(1)))
    if fmt == 'B':
        return enc_b(opcode, f3, reg(args[0]), reg(args[1]), value_of(args[2]) - address)
    if fmt == 'U':
        return enc_u(opcode, reg(args[0]), value_of(args[1]))
    if fmt == 'J':
        if len(args) == 1:                                     # jal label  ==  jal ra, label
            args = ['ra', args[0]]
        return enc_j(opcode, reg(args[0]), value_of(args[1]) - address)
    raise ValueError(op)


def print_listing(program):
    for address, word, text in program['listing']:
        print(f'{address:08x}:  {word:08x}   {text}')


def write_hex(words, path):
    with open(path, 'w') as fh:
        for w in words:
            fh.write(f'{w:08x}\n')
