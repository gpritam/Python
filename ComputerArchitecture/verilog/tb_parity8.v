module tb_parity8;

reg [7:0] x;
wire p;

initial begin
    $from_myhdl(
        x
    );
    $to_myhdl(
        p
    );
end

parity8 dut(
    x,
    p
);

endmodule
