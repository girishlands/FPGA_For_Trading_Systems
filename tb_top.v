`timescale 1ns/1ps
module tb_top;
  reg clk=0; always #2 clk=~clk; reg rst=1;
  reg snap_start=0, lv=0, lsnap=0, lside=0, tv=0, tbm=0, decide=0, eqv=0;
  reg [31:0] lpx=0, lq=0, tq=0; reg [63:0] sid=0, f=0, l=0;
  wire ov, ob, kill, deg; wire [31:0] oq; wire [1:0] ss; wire [15:0] gc, mo;
  lob_infer_top dut(.clk(clk),.rst(rst),.snap_start(snap_start),.snap_id(sid),.lvl_valid(lv),.lvl_is_snap(lsnap),
    .lvl_side(lside),.lvl_px(lpx),.lvl_qty(lq),.lvl_first_id(f),.lvl_final_id(l),.trd_valid(tv),.trd_qty(tq),
    .trd_is_buyer_maker(tbm),.decide(decide),.position_lots(32'sd0),.equity_valid(eqv),.equity(48'sd0),
    .max_position_lots(32'd1000),.fat_finger_max_lots(32'd500),.max_drawdown(48'd50),.margin_threshold(16'd1),
    .order_valid(ov),.order_buy(ob),.order_qty(oq),.kill_switch(kill),.seq_state(ss),.book_degraded(deg),
    .gap_count(gc),.mlp_overflows(mo));
  task lvl(input s, input [31:0] p, input [31:0] q); begin lside=s; lpx=p; lq=q; lsnap=1; lv=1; @(posedge clk); #1 lv=0; end endtask
  integer k;
  initial begin
    repeat(3) @(posedge clk); #1 rst=0;
    sid=10; snap_start=1; @(posedge clk); #1 snap_start=0;
    lvl(0,1000,30); lvl(0,999,20); lvl(1,1002,10); lvl(1,1003,10);
    tq=5; tbm=0; tv=1; @(posedge clk); #1 tbm=1; tq=2; @(posedge clk); #1 tv=0;
    decide=1; @(posedge clk); #1 decide=0;
    for (k=0;k<200;k=k+1) @(posedge clk);
    #1 $display("feat spread=%0d imb1=%0d imb2=%0d bsum=%0d asum=%0d tvol=%0d dmid=%0d qd=%0d",
      $signed(dut.u_feat.feat_flat[31:0]),$signed(dut.u_feat.feat_flat[63:32]),$signed(dut.u_feat.feat_flat[95:64]),
      $signed(dut.u_feat.feat_flat[127:96]),$signed(dut.u_feat.feat_flat[159:128]),$signed(dut.u_feat.feat_flat[191:160]),
      $signed(dut.u_feat.feat_flat[223:192]),$signed(dut.u_feat.feat_flat[255:224]));
    $finish;
  end
endmodule
