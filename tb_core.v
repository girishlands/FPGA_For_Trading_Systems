`timescale 1ns/1ps
// Directed tests mirroring: risk limits/kill switch, gap handling/resync, top-N depth policy.
module tb_core;
    reg clk = 0; always #2 clk = ~clk;
    reg rst = 1;
    integer errs = 0;
    task check(input cond, input [255:0] name);
        if (!cond) begin errs = errs + 1; $display("FAIL: %0s", name); end
    endtask

    // ---------------- risk ----------------
    reg signed [31:0] pos = 0; reg side_buy = 1; reg [31:0] qty = 0;
    reg bvalid = 1, bdeg = 0; reg eq_v = 0; reg signed [47:0] eq = 0;
    wire approve, kill;
    risk_manager u_risk(.clk(clk),.rst(rst),.max_position_lots(32'd200),.fat_finger_max_lots(32'd150),
        .max_drawdown(48'd10),.position_lots(pos),.side_buy(side_buy),.qty_lots(qty),
        .book_valid(bvalid),.book_degraded(bdeg),.approve(approve),
        .equity_valid(eq_v),.equity(eq),.kill_switch(kill));

    // ---------------- seq gate ----------------
    reg snap = 0; reg [63:0] sid = 0; reg dv = 0; reg [63:0] fid = 0, lid = 0;
    wire dpass, halt; wire [1:0] sstate; wire [15:0] gaps;
    seq_gate u_seq(.clk(clk),.rst(rst),.snap_start(snap),.snap_id(sid),.diff_valid(dv),
        .first_id(fid),.final_id(lid),.diff_pass(dpass),.state(sstate),.halt_signals(halt),.gap_count(gaps));
    task diff(input [63:0] U, input [63:0] u, input exp_pass);
        begin
            fid = U; lid = u; dv = 1; #1; check(dpass === exp_pass, "seq diff_pass");
            @(posedge clk); #1; dv = 0;
        end
    endtask
    task snapshot(input [63:0] id);
        begin sid = id; snap = 1; @(posedge clk); #1; snap = 0; end
    endtask

    // ---------------- book (N=3 to force depth policy) ----------------
    reg bclear = 0, uv = 0, uside = 0; reg [31:0] upx = 0, uqty = 0;
    wire [31:0] bpx, apx, bq, aq; wire [35:0] bs, as_; wire bok, bdegr; wire [15:0] bd, ad;
    hw_book #(.N(3),.DEPTH_K(2)) u_book(.clk(clk),.rst(rst),.clear(bclear),.upd_valid(uv),.upd_side(uside),
        .upd_px(upx),.upd_qty(uqty),.bid_px(bpx),.ask_px(apx),.bid_qty(bq),.ask_qty(aq),
        .bid_sum_k(bs),.ask_sum_k(as_),.book_ok(bok),.degraded(bdegr),.bid_drops(bd),.ask_drops(ad));
    task lvl(input side, input [31:0] px, input [31:0] q);
        begin uside = side; upx = px; uqty = q; uv = 1; @(posedge clk); #1; uv = 0; end
    endtask

    initial begin
        repeat (3) @(posedge clk); #1; rst = 0;

        // risk
        pos = 0; side_buy = 1; qty = 100; #1; check(approve, "risk ok");
        qty = 180; #1; check(!approve, "risk fat finger");
        pos = 150; qty = 100; #1; check(!approve, "risk position cap");
        pos = 0; qty = 50; bvalid = 0; #1; check(!approve, "risk invalid book");
        bvalid = 1; bdeg = 1; #1; check(!approve, "risk degraded book");
        bdeg = 0; #1; check(approve, "risk ok again");
        eq = 20; eq_v = 1; @(posedge clk); #1; eq = 9; @(posedge clk); #1; eq_v = 0;
        check(kill, "kill switch"); check(!approve, "risk blocked by kill");

        // seq gate
        diff(90, 95, 0);                      // before snapshot
        snapshot(100);
        diff(96, 100, 0);                     // stale
        diff(101, 105, 1);                    // bridge
        diff(110, 112, 0); check(sstate == 2 && halt, "seq INVALID");
        diff(113, 115, 0);
        snapshot(200); check(sstate == 1 && !halt, "seq resync VALID");
        diff(200, 205, 1);
        check(gaps == 1, "seq gap count");

        // book
        lvl(0, 100, 10); lvl(0, 99, 10); lvl(0, 98, 10);
        check(bpx == 100 && bd == 0, "book bid best 100");
        lvl(0, 101, 7);                       // pushes 98 out
        check(bpx == 101 && bq == 7 && bd == 1, "book insert+drop");
        check(bs == 17, "book sum top2");
        lvl(0, 97, 5);                        // worse than all N -> drop
        check(bd == 2 && bpx == 101, "book worse-than-N drop");
        lvl(0, 101, 0);                       // delete top while drops occurred
        check(bpx == 100 && bdegr, "book degraded after delete");
        lvl(1, 102, 5); lvl(1, 101, 3);
        check(apx == 101, "book ask best");     // crossed with bid 100? 101>100 -> uncrossed
        check(bok, "book ok");
        bclear = 1; @(posedge clk); #1; bclear = 0;
        check(!bok && !bdegr, "book clear");

        if (errs == 0) $display("TB_CORE PASS"); else $display("TB_CORE FAILED errs=%0d", errs);
        $finish;
    end
endmodule
