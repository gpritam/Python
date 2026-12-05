'''Helpers for the ARCH computer architecture notebooks (written in ARCH 05).'''
import os
import glob
import matplotlib.pyplot as plt

C0, C1 = '#2a6f97', '#c8553d'


def simulate(top, name='wave', directory='waves', trace=True, duration=None):
    '''Run a MyHDL testbench; with trace=True write directory/name.vcd and return its path.'''
    os.makedirs(directory, exist_ok=True)
    for old in glob.glob(os.path.join(directory, name + '.vcd*')):
        os.remove(old)
    top.config_sim(trace=trace, directory=directory, name=name)
    top.run_sim(duration, quiet=True)
    top.quit_sim()
    return os.path.join(directory, name + '.vcd')


def read_vcd(path):
    '''Return ({name: (width, [(time, value), ...])}, end_time) from a VCD file.'''
    codes, widths, changes, order, aliases = {}, {}, {}, [], {}
    t, in_header = 0, True
    with open(path) as fh:
        for line in fh:
            w = line.split()
            if not w:
                continue
            if in_header:
                if w[0] == '$var':
                    code, name = w[3], w[4]
                    if code not in codes:                      # first name of this wire
                        codes[code], widths[name] = name, int(w[2])
                        changes[name] = []
                        order.append(name)
                    aliases.setdefault(name, codes[code])       # the same wire seen inside a sub-block
                elif w[0] == '$enddefinitions':
                    in_header = False
                continue
            token = w[0]
            if token.startswith('#'):
                t = int(token[1:])
            elif token.startswith('$'):
                continue
            elif token[0] == 's':                                     # string value (MyHDL enum states)
                changes[codes[w[1]]].append((t, token[1:]))
            elif token[0] in 'bB':
                bits = token[1:].replace('x', '0').replace('z', '0')
                changes[codes[w[1]]].append((t, int(bits, 2)))
            else:
                changes[codes[token[1:]]].append((t, 1 if token[0] == '1' else 0))
    data = {name: (widths[name], changes[name]) for name in order}
    for alias, first in aliases.items():
        data.setdefault(alias, data[first])
    return data, t


def plot_vcd(path, signals=None, title=None, radix='dec', end=None):
    '''Plot signals from a VCD file: 1-bit signals as lines, buses as labelled boxes.
    radix: "dec", "hex" or "signed".'''
    data, t_end = read_vcd(path)
    end = end or t_end
    seen = set()                                           # default: each wire once
    names = signals or [n for n, (_, ch) in data.items() if id(ch) not in seen and not seen.add(id(ch))]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(names) + 0.8))
    for row, name in enumerate(names):
        width, changes = data[name]
        y = 1.5 * (len(names) - 1 - row)
        times = [c[0] for c in changes] + [end]
        for (t0, v), t1 in zip(changes, times[1:]):
            t1 = min(t1, end)
            if t1 <= t0:
                continue
            if width == 1 and not isinstance(v, str):
                ax.plot([t0, t1], [y + v, y + v], color=C0, lw=1.6)
                ax.plot([t0, t0], [y, y + 1], color=C0, lw=0.6, alpha=0.5)
            else:
                if radix == 'signed' and not isinstance(v, str) and v >> (width - 1):
                    v -= 1 << width
                text = v if isinstance(v, str) else (format(v, 'X') if radix == 'hex' else str(v))
                ax.add_patch(plt.Rectangle((t0, y), t1 - t0, 1, fill=False, edgecolor=C1, lw=1))
                ax.text((t0 + t1) / 2, y + 0.5, text, ha='center', va='center', fontsize=8, clip_on=True)
        ax.text(-0.01 * end, y + 0.5, name, ha='right', va='center', fontsize=9)
    ax.set_xlim(0, end)
    ax.set_ylim(-0.3, 1.5 * len(names))
    ax.set_yticks([])
    ax.set_xlabel('time (ns)')
    ax.spines['left'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.show()
