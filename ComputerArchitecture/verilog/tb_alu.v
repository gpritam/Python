module tb_alu;

reg [3:0] alu_op;
reg [31:0] a;
reg [31:0] b;
wire [31:0] result;
wire zero;

initial begin
    $from_myhdl(
        alu_op,
        a,
        b
    );
    $to_myhdl(
        result,
        zero
    );
end

alu dut(
    alu_op,
    a,
    b,
    result,
    zero
);

endmodule
