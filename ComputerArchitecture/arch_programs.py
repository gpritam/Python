"""Programs used throughout the ARCH course (written in ARCH 12)."""

SUM_ARRAY = '''
        la   t0, array          # t0 = address of the first element
        li   t1, 5              # t1 = number of elements left
        li   a0, 0              # a0 = running sum
loop:   lw   t2, 0(t0)          # t2 = current element
        add  a0, a0, t2
        addi t0, t0, 4
        addi t1, t1, -1
        bnez t1, loop
        ebreak
.data
array:  .word 12, -5, 30, 7, 6
'''


def heat_source(n_points, n_steps, left, right):
    """assembly for explicit 1-D heat conduction with r = 1/4; temperatures in fixed point (x 256)"""
    init = [left] + [0] * (n_points - 2) + [right]
    words = ', '.join(str(v) for v in init)
    return f"""
# 1-D heat conduction in a rod: explicit scheme with r = 1/4, temperatures x 256 (fixed point)
        la   s0, u_a              # s0 -> current temperatures
        la   s1, u_b              # s1 -> next temperatures
        li   s2, {n_steps}        # time steps to do
time:   addi t0, s0, 4            # t0 -> current[1]
        addi t1, s1, 4            # t1 -> next[1]
        li   t2, {n_points - 2}   # interior points
space:  lw   a0, -4(t0)           # left neighbour
        lw   a1, 0(t0)            # this point
        lw   a2, 4(t0)            # right neighbour
        add  a3, a0, a2
        slli a4, a1, 1
        sub  a3, a3, a4           # u[i-1] - 2 u[i] + u[i+1]
        srai a3, a3, 2            # times r = 1/4
        add  a3, a1, a3
        sw   a3, 0(t1)
        addi t0, t0, 4
        addi t1, t1, 4
        addi t2, t2, -1
        bnez t2, space
        mv   t3, s0               # swap the two arrays
        mv   s0, s1
        mv   s1, t3
        addi s2, s2, -1
        bnez s2, time
        mv   a0, s0               # a0 -> final temperatures
        ebreak

.data
u_a:    .word {words}
u_b:    .word {words}
"""
