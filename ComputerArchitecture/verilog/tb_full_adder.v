module tb_full_adder;

reg a;
reg b;
reg cin;
wire s;
wire cout;

initial begin
    $from_myhdl(
        a,
        b,
        cin
    );
    $to_myhdl(
        s,
        cout
    );
end

full_adder dut(
    a,
    b,
    cin,
    s,
    cout
);

endmodule
