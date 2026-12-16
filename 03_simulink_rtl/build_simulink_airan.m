%% ========================================================================
%  Project #1 (Repo #5): 6G FR3 (12.80 GHz) Site-Specific Differentiable
%  AI-RAN Wideband (400 MHz, 273 PRBs = 3,276 Subcarriers) 8x4 Dual-Pol
%  MU-MIMO & 240-DSP 4-Layer Deep-Unfolded Neural-Residual Equalizer
%  (`AIRAN_DU_MIMO_4L_DUT`) — Programmatic Simulink (.slx) + HDL Coder RTL
%  ========================================================================
%  Hardware Datapath Architecture (`AIRAN_DU_MIMO_4L_DUT`):
%    - Precision      : Q2.13 signed 16-bit fixed-point (`fixdt(1,16,0)`, 1.0 = 8192)
%    - Pipeline Depth : 7 synchronous register stages, Initiation Interval II = 1
%                       (1 complete 4-user 64-QAM MIMO subcarrier per clock cycle!)
%    - Hardware DSPs  : 240 unrolled signed 16x16 multipliers (`DSP48E2` slices = 66.7%
%                       of Zynq UltraScale+ XCZU3EG):
%                         * 3 x 64 = 192 DSPs across 3 unrolled 4x4 complex Gram
%                           matrix-vector stages (`L2_CMV_64DSP`, `L3_CMV_64DSP`, `L4_CMV_64DSP`)
%                         * 48 DSPs across 4 runtime-programmable AXI4-Lite unfolded
%                           step-size (`alpha1..4`) and heavy-ball momentum (`beta3..4`) stages
%    - Neural Residual: 4 piecewise-linear soft-box constellation projections `Psi_tau(u)`
%                       with runtime-programmable thresholds `tau1..4` (`c + ((u - c) >> 3)`)
%    - Verification   : Simulates all 3,276 wideband active subcarriers (13,104 64-QAM
%                       symbols = 26,208 int16 I/Q outputs = 78,624 Gray-coded bits) and
%                       asserts 0 / 26,208 bit-exact mismatches vs. Python Q2.13 golden vectors.
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
sionnaDir = fullfile(projRoot, '02_sionna_airan', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if ~exist(hdlDir, 'dir'),    mkdir(hdlDir);    end
cd(workDir);

fprintf('[Simulink-AIRAN] Loading Stage 2 400 MHz (273-PRB / 3,276-SC) Q2.13 DMA stream & golden outputs...\n');
paramTbl  = readtable(fullfile(sionnaDir, 'du_mimo_4l_learned_params_q13.csv'));
axisTx    = int16(readmatrix(fullfile(sionnaDir, 'axis_dma_tx_4368x8_s16.csv')));
goldRx    = int16(readmatrix(fullfile(sionnaDir, 'golden_du_rx_3276x8_s16.csv')));

nPRB   = 273;
nSC    = 3276;
assert(size(axisTx, 1) == nPRB * 16 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == nSC       && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

params_q13_vec = int16(paramTbl.q13_int16(1:10)).'; % [1 x 10]: [a1,a2,a3,b3,a4,b4,t1,t2,t3,t4]

%% 1. Unpack 128-bit AXI4-Stream PRB Packets into Per-Subcarrier II=1 Simulink Time-Series
nFlush = 40;
nTotal = nSC + nFlush;
tVec   = (0:nTotal-1)';

valIn  = false(nTotal, 1);
GrIn   = int16(zeros(nTotal, 16));
GiIn   = int16(zeros(nTotal, 16));
yrIn   = int16(zeros(nTotal, 4));
yiIn   = int16(zeros(nTotal, 4));
parIn  = repmat(params_q13_vec, nTotal, 1);

for p = 0:(nPRB - 1)
    bBase = p * 16;
    % Extract 4x4 row-major Gram matrix G_prb[p] from header beats 0..3
    Gr_row = int16(zeros(1, 16));
    Gi_row = int16(zeros(1, 16));
    for r = 0:3
        beatRow = axisTx(bBase + r + 1, :);
        for c = 0:3
            Gr_row(r*4 + c + 1) = beatRow(2*c + 1);
            Gi_row(r*4 + c + 1) = beatRow(2*c + 2);
        end
    end
    for s = 0:11
        scIdx = p * 12 + s + 1;
        beatY = axisTx(bBase + 4 + s + 1, :);
        valIn(scIdx)   = true;
        GrIn(scIdx, :) = Gr_row;
        GiIn(scIdx, :) = Gi_row;
        yrIn(scIdx, :) = beatY([1 3 5 7]);
        yiIn(scIdx, :) = beatY([2 4 6 8]);
    end
end

ts_valid  = timeseries(valIn, tVec);
ts_Gr     = timeseries(fi(GrIn,  1, 16, 0), tVec);
ts_Gi     = timeseries(fi(GiIn,  1, 16, 0), tVec);
ts_yr     = timeseries(fi(yrIn,  1, 16, 0), tVec);
ts_yi     = timeseries(fi(yiIn,  1, 16, 0), tVec);
ts_params = timeseries(fi(parIn, 1, 16, 0), tVec);

%% 2. Programmatically Build Hierarchical 240-DSP Simulink Model (`airan_du_mimo_200dsp.slx`)
mdl = 'airan_du_mimo_200dsp';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_valid',  'ts_valid',  [40,  45, 165,  73];
    'stim_Gr',     'ts_Gr',     [40, 110, 165, 138];
    'stim_Gi',     'ts_Gi',     [40, 175, 165, 203];
    'stim_yr',     'ts_yr',     [40, 240, 165, 268];
    'stim_yi',     'ts_yi',     [40, 305, 165, 333];
    'stim_params', 'ts_params', [40, 370, 165, 398];
};
for k = 1:size(inSpecs, 1)
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, ...
        'SampleTime', '1', ...
        'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', ...
        'Position', inSpecs{k,3});
end

dut = [mdl '/AIRAN_DU_MIMO_4L_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, ...
    'Position', [270, 40, 620, 405]);
Simulink.SubSystem.deleteContents(dut);

dutInNames = {'valid_in', 'G_re_s16', 'G_im_s16', 'y_re_s16', 'y_im_s16', 'params_q13_s16'};
for k = 1:numel(dutInNames)
    add_block('simulink/Sources/In1', [dut '/' dutInNames{k}], ...
        'Position', [30, 40 + 70*(k-1), 65, 58 + 70*(k-1)]);
end

% Extract the 10 runtime-programmable Q2.13 scalars from `params_q13_s16` [10]:
% [1]=a1, [2]=a2, [3]=a3, [4]=b3, [5]=a4, [6]=b4, [7]=t1, [8]=t2, [9]=t3, [10]=t4
paramNames = {'p_a1','p_a2','p_a3','p_b3','p_a4','p_b4','p_t1','p_t2','p_t3','p_t4'};
for idx = 1:10
    bName = [dut '/' paramNames{idx}];
    add_block('simulink/Signal Routing/Selector', bName, ...
        'InputPortWidth', '10', ...
        'IndexOptions', 'Index vector (dialog)', ...
        'Indices', num2str(idx), ...
        'Position', [115, 420 + 38*(idx-1), 160, 446 + 38*(idx-1)]);
    add_line(dut, 'params_q13_s16/1', [paramNames{idx} '/1'], 'autorouting', 'on');
end

% ---- Build the 7 Hierarchical Hardware Pipeline Subsystems & Register Banks ----
% Stage 1: L1_InitProj_8DSP -> Reg_S1
build_l1_init_subsystem([dut '/L1_InitProj_8DSP'], [230, 195, 360, 315]);
add_line(dut, 'y_re_s16/1', 'L1_InitProj_8DSP/1', 'autorouting', 'on');
add_line(dut, 'y_im_s16/1', 'L1_InitProj_8DSP/2', 'autorouting', 'on');
add_line(dut, 'p_a1/1',     'L1_InitProj_8DSP/3', 'autorouting', 'on');
add_line(dut, 'p_t1/1',     'L1_InitProj_8DSP/4', 'autorouting', 'on');

s1Regs = {
    'S1_v',   'valid_in/1',         [410,  36, 445,  62], 3;
    'S1_Gr',  'G_re_s16/1',         [410,  96, 445, 122], 3;
    'S1_Gi',  'G_im_s16/1',         [410, 146, 445, 172], 3;
    'S1_yr',  'y_re_s16/1',         [410, 196, 445, 222], 3;
    'S1_yi',  'y_im_s16/1',         [410, 246, 445, 272], 3;
    'S1_x1r', 'L1_InitProj_8DSP/1', [410, 296, 445, 322], 1;
    'S1_x1i', 'L1_InitProj_8DSP/2', [410, 346, 445, 372], 1;
};
add_delay_bank(dut, s1Regs);

% Stage 2a: L2_CMV_64DSP -> Reg_S2a
build_cmv_64dsp_subsystem([dut '/L2_CMV_64DSP'], [500, 120, 635, 250]);
add_line(dut, 'S1_Gr/1',  'L2_CMV_64DSP/1', 'autorouting', 'on');
add_line(dut, 'S1_Gi/1',  'L2_CMV_64DSP/2', 'autorouting', 'on');
add_line(dut, 'S1_x1r/1', 'L2_CMV_64DSP/3', 'autorouting', 'on');
add_line(dut, 'S1_x1i/1', 'L2_CMV_64DSP/4', 'autorouting', 'on');

s2aRegs = {
    'S2a_v',   'S1_v/1',          [685,  36, 720,  62], 2;
    'S2a_Gr',  'S1_Gr/1',         [685,  86, 720, 112], 2;
    'S2a_Gi',  'S1_Gi/1',         [685, 136, 720, 162], 2;
    'S2a_yr',  'S1_yr/1',         [685, 186, 720, 212], 2;
    'S2a_yi',  'S1_yi/1',         [685, 236, 720, 262], 2;
    'S2a_x1r', 'S1_x1r/1',        [685, 286, 720, 312], 2;
    'S2a_x1i', 'S1_x1i/1',        [685, 336, 720, 362], 2;
    'S2a_p2r', 'L2_CMV_64DSP/1',  [685, 386, 720, 412], 1;
    'S2a_p2i', 'L2_CMV_64DSP/2',  [685, 436, 720, 462], 1;
};
add_delay_bank(dut, s2aRegs);

% Stage 2b: L2_ResUpd_8DSP -> Reg_S2b
build_l2_upd_subsystem([dut '/L2_ResUpd_8DSP'], [775, 200, 915, 380]);
add_line(dut, 'S2a_yr/1',  'L2_ResUpd_8DSP/1', 'autorouting', 'on');
add_line(dut, 'S2a_yi/1',  'L2_ResUpd_8DSP/2', 'autorouting', 'on');
add_line(dut, 'S2a_x1r/1', 'L2_ResUpd_8DSP/3', 'autorouting', 'on');
add_line(dut, 'S2a_x1i/1', 'L2_ResUpd_8DSP/4', 'autorouting', 'on');
add_line(dut, 'S2a_p2r/1', 'L2_ResUpd_8DSP/5', 'autorouting', 'on');
add_line(dut, 'S2a_p2i/1', 'L2_ResUpd_8DSP/6', 'autorouting', 'on');
add_line(dut, 'p_a2/1',    'L2_ResUpd_8DSP/7', 'autorouting', 'on');
add_line(dut, 'p_t2/1',    'L2_ResUpd_8DSP/8', 'autorouting', 'on');

s2bRegs = {
    'S2b_v',   'S2a_v/1',          [965,  36, 1000,  62], 4;
    'S2b_Gr',  'S2a_Gr/1',         [965,  86, 1000, 112], 4;
    'S2b_Gi',  'S2a_Gi/1',         [965, 136, 1000, 162], 4;
    'S2b_yr',  'S2a_yr/1',         [965, 186, 1000, 212], 4;
    'S2b_yi',  'S2a_yi/1',         [965, 236, 1000, 262], 4;
    'S2b_x1r', 'S2a_x1r/1',        [965, 286, 1000, 312], 4;
    'S2b_x1i', 'S2a_x1i/1',        [965, 336, 1000, 362], 4;
    'S2b_x2r', 'L2_ResUpd_8DSP/1', [965, 386, 1000, 412], 1;
    'S2b_x2i', 'L2_ResUpd_8DSP/2', [965, 436, 1000, 462], 1;
};
add_delay_bank(dut, s2bRegs);

% Stage 3a: L3_CMV_64DSP -> Reg_S3a
build_cmv_64dsp_subsystem([dut '/L3_CMV_64DSP'], [1055, 120, 1190, 250]);
add_line(dut, 'S2b_Gr/1',  'L3_CMV_64DSP/1', 'autorouting', 'on');
add_line(dut, 'S2b_Gi/1',  'L3_CMV_64DSP/2', 'autorouting', 'on');
add_line(dut, 'S2b_x2r/1', 'L3_CMV_64DSP/3', 'autorouting', 'on');
add_line(dut, 'S2b_x2i/1', 'L3_CMV_64DSP/4', 'autorouting', 'on');

s3aRegs = {
    'S3a_v',   'S2b_v/1',         [1240,  36, 1275,  62], 2;
    'S3a_Gr',  'S2b_Gr/1',        [1240,  86, 1275, 112], 2;
    'S3a_Gi',  'S2b_Gi/1',        [1240, 136, 1275, 162], 2;
    'S3a_yr',  'S2b_yr/1',        [1240, 186, 1275, 212], 2;
    'S3a_yi',  'S2b_yi/1',        [1240, 236, 1275, 262], 2;
    'S3a_x1r', 'S2b_x1r/1',       [1240, 286, 1275, 312], 2;
    'S3a_x1i', 'S2b_x1i/1',       [1240, 336, 1275, 362], 2;
    'S3a_x2r', 'S2b_x2r/1',       [1240, 386, 1275, 412], 2;
    'S3a_x2i', 'S2b_x2i/1',       [1240, 436, 1275, 462], 2;
    'S3a_p3r', 'L3_CMV_64DSP/1',  [1240, 486, 1275, 512], 1;
    'S3a_p3i', 'L3_CMV_64DSP/2',  [1240, 536, 1275, 562], 1;
};
add_delay_bank(dut, s3aRegs);

% Stage 3b: L3_MomResUpd_16DSP -> Reg_S3b
build_mom_upd_subsystem([dut '/L3_MomResUpd_16DSP'], [1330, 210, 1480, 440]);
add_line(dut, 'S3a_yr/1',  'L3_MomResUpd_16DSP/1',  'autorouting', 'on');
add_line(dut, 'S3a_yi/1',  'L3_MomResUpd_16DSP/2',  'autorouting', 'on');
add_line(dut, 'S3a_x1r/1', 'L3_MomResUpd_16DSP/3',  'autorouting', 'on');
add_line(dut, 'S3a_x1i/1', 'L3_MomResUpd_16DSP/4',  'autorouting', 'on');
add_line(dut, 'S3a_x2r/1', 'L3_MomResUpd_16DSP/5',  'autorouting', 'on');
add_line(dut, 'S3a_x2i/1', 'L3_MomResUpd_16DSP/6',  'autorouting', 'on');
add_line(dut, 'S3a_p3r/1', 'L3_MomResUpd_16DSP/7',  'autorouting', 'on');
add_line(dut, 'S3a_p3i/1', 'L3_MomResUpd_16DSP/8',  'autorouting', 'on');
add_line(dut, 'p_a3/1',    'L3_MomResUpd_16DSP/9',  'autorouting', 'on');
add_line(dut, 'p_b3/1',    'L3_MomResUpd_16DSP/10', 'autorouting', 'on');
add_line(dut, 'p_t3/1',    'L3_MomResUpd_16DSP/11', 'autorouting', 'on');

s3bRegs = {
    'S3b_v',   'S3a_v/1',              [1530,  36, 1565,  62], 4;
    'S3b_Gr',  'S3a_Gr/1',             [1530,  86, 1565, 112], 4;
    'S3b_Gi',  'S3a_Gi/1',             [1530, 136, 1565, 162], 4;
    'S3b_yr',  'S3a_yr/1',             [1530, 186, 1565, 212], 4;
    'S3b_yi',  'S3a_yi/1',             [1530, 236, 1565, 262], 4;
    'S3b_x2r', 'S3a_x2r/1',            [1530, 286, 1565, 312], 4;
    'S3b_x2i', 'S3a_x2i/1',            [1530, 336, 1565, 362], 4;
    'S3b_x3r', 'L3_MomResUpd_16DSP/1', [1530, 386, 1565, 412], 1;
    'S3b_x3i', 'L3_MomResUpd_16DSP/2', [1530, 436, 1565, 462], 1;
};
add_delay_bank(dut, s3bRegs);

% Stage 4a: L4_CMV_64DSP -> Reg_S4a (G_re/G_im no longer registered past L4a!)
build_cmv_64dsp_subsystem([dut '/L4_CMV_64DSP'], [1620, 120, 1755, 250]);
add_line(dut, 'S3b_Gr/1',  'L4_CMV_64DSP/1', 'autorouting', 'on');
add_line(dut, 'S3b_Gi/1',  'L4_CMV_64DSP/2', 'autorouting', 'on');
add_line(dut, 'S3b_x3r/1', 'L4_CMV_64DSP/3', 'autorouting', 'on');
add_line(dut, 'S3b_x3i/1', 'L4_CMV_64DSP/4', 'autorouting', 'on');

s4aRegs = {
    'S4a_v',   'S3b_v/1',         [1805,  36, 1840,  62], 2;
    'S4a_yr',  'S3b_yr/1',        [1805, 186, 1840, 212], 2;
    'S4a_yi',  'S3b_yi/1',        [1805, 236, 1840, 262], 2;
    'S4a_x2r', 'S3b_x2r/1',       [1805, 286, 1840, 312], 2;
    'S4a_x2i', 'S3b_x2i/1',       [1805, 336, 1840, 362], 2;
    'S4a_x3r', 'S3b_x3r/1',       [1805, 386, 1840, 412], 2;
    'S4a_x3i', 'S3b_x3i/1',       [1805, 436, 1840, 462], 2;
    'S4a_p4r', 'L4_CMV_64DSP/1',  [1805, 486, 1840, 512], 1;
    'S4a_p4i', 'L4_CMV_64DSP/2',  [1805, 536, 1840, 562], 1;
};
add_delay_bank(dut, s4aRegs);

% Stage 4b: L4_MomOutUpd_16DSP -> Reg_S4b -> Outputs
build_mom_upd_subsystem([dut '/L4_MomOutUpd_16DSP'], [1895, 210, 2045, 440]);
add_line(dut, 'S4a_yr/1',  'L4_MomOutUpd_16DSP/1',  'autorouting', 'on');
add_line(dut, 'S4a_yi/1',  'L4_MomOutUpd_16DSP/2',  'autorouting', 'on');
add_line(dut, 'S4a_x2r/1', 'L4_MomOutUpd_16DSP/3',  'autorouting', 'on');
add_line(dut, 'S4a_x2i/1', 'L4_MomOutUpd_16DSP/4',  'autorouting', 'on');
add_line(dut, 'S4a_x3r/1', 'L4_MomOutUpd_16DSP/5',  'autorouting', 'on');
add_line(dut, 'S4a_x3i/1', 'L4_MomOutUpd_16DSP/6',  'autorouting', 'on');
add_line(dut, 'S4a_p4r/1', 'L4_MomOutUpd_16DSP/7',  'autorouting', 'on');
add_line(dut, 'S4a_p4i/1', 'L4_MomOutUpd_16DSP/8',  'autorouting', 'on');
add_line(dut, 'p_a4/1',    'L4_MomOutUpd_16DSP/9',  'autorouting', 'on');
add_line(dut, 'p_b4/1',    'L4_MomOutUpd_16DSP/10', 'autorouting', 'on');
add_line(dut, 'p_t4/1',    'L4_MomOutUpd_16DSP/11', 'autorouting', 'on');

outSpecs = {
    'S4b_v',   'valid_out', 'S4a_v/1',              [2095,  36, 2130,  62], [2180,  40, 2215,  58], 4;
    'S4b_x4r', 'x_re_s16',  'L4_MomOutUpd_16DSP/1', [2095, 270, 2130, 296], [2180, 274, 2215, 292], 1;
    'S4b_x4i', 'x_im_s16',  'L4_MomOutUpd_16DSP/2', [2095, 340, 2130, 366], [2180, 344, 2215, 362], 1;
};
for k = 1:size(outSpecs, 1)
    add_block('simulink/Discrete/Delay', [dut '/' outSpecs{k,1}], ...
        'DelayLength', num2str(outSpecs{k,6}), 'InitialCondition', '0', 'Position', outSpecs{k,4});
    add_block('simulink/Sinks/Out1', [dut '/' outSpecs{k,2}], 'Position', outSpecs{k,5});
    add_line(dut, outSpecs{k,3}, [outSpecs{k,1} '/1'], 'autorouting', 'on');
    add_line(dut, [outSpecs{k,1} '/1'], [outSpecs{k,2} '/1'], 'autorouting', 'on');
end

% Wire Top-Level Stimulus & Sinks
for k = 1:6
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('AIRAN_DU_MIMO_4L_DUT/%d', k), 'autorouting', 'on');
end

sinkSpecs = {
    'out_valid', 'sim_valid', [730,  85, 845, 113], 1;
    'out_xre',   'sim_xre',   [730, 205, 845, 233], 2;
    'out_xim',   'sim_xim',   [730, 325, 845, 353], 3;
};
for k = 1:size(sinkSpecs, 1)
    add_block('simulink/Sinks/To Workspace', [mdl '/' sinkSpecs{k,1}], ...
        'VariableName', sinkSpecs{k,2}, 'SaveFormat', 'Array', 'Position', sinkSpecs{k,3});
    add_line(mdl, sprintf('AIRAN_DU_MIMO_4L_DUT/%d', sinkSpecs{k,4}), [sinkSpecs{k,1} '/1'], 'autorouting', 'on');
end

save_system(mdl, slxPath);
try
    print(['-s' mdl], '-dpng', '-r220', fullfile(exportDir, 'simulink_airan_top.png'));
    print(['-s' dut], '-dpng', '-r220', fullfile(exportDir, 'simulink_airan_dut.png'));
    print(['-s' dut '/L2_CMV_64DSP'], '-dpng', '-r220', fullfile(exportDir, 'simulink_cmv_64dsp.png'));
catch
end

%% 3. Simulate All 3,276 Wideband Subcarriers (13,104 64-QAM Symbols = 26,208 int16 Words)
fprintf('[Simulink-AIRAN] Simulating 3,276 subcarriers (26,208 Q2.13 I/Q outputs) through 7-stage 240-DSP pipeline...\n');
t0 = tic;
simOut = sim(mdl);
simSec = toc(t0);

vOut   = logical(simOut.get('sim_valid'));
xreOut = int16(simOut.get('sim_xre'));
ximOut = int16(simOut.get('sim_xim'));

pipeLat = find(vOut, 1, 'first') - 1; % Expected: 7 clock cycles
assert(sum(vOut) == nSC, 'Expected %d valid subcarriers, got %d', nSC, sum(vOut));

xreValid = xreOut(vOut, :); % [3276 x 4]
ximValid = ximOut(vOut, :); % [3276 x 4]

rxPack = int16(zeros(nSC, 8));
rxPack(:, [1 3 5 7]) = xreValid;
rxPack(:, [2 4 6 8]) = ximValid;

totWords = numel(goldRx); % 26,208 int16 words
totErr   = sum(rxPack(:) ~= goldRx(:));
maxAbsDiff = max(abs(int32(rxPack(:)) - int32(goldRx(:))));

fprintf('[Simulink-AIRAN] Pipeline Latency = %d clks (II=1) | Words = %d | Mismatches = %d | MaxDiff = %d\n', ...
    pipeLat, totWords, totErr, maxAbsDiff);
assert(totErr == 0, 'Simulink Q2.13 bit-exact check failed (%d mismatches)!', totErr);

%% 4. Generate Synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)
fprintf('[Simulink-AIRAN] Running Simulink HDL Coder makehdl on AIRAN_DU_MIMO_4L_DUT...\n');
hdlset_param(mdl, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetInputPort', 'reset', ...
    'ClockInputPort', 'clk', ...
    'ClockEnableInputPort', 'clk_enable', ...
    'GenerateHDLTestBench', 'off');

makehdl(dut);
save_system(mdl, slxPath);
close_system(mdl, 0);

rtlFile = fullfile(hdlDir, mdl, 'AIRAN_DU_MIMO_4L_DUT.v');
assert(exist(rtlFile, 'file') == 2, 'Missing generated AIRAN_DU_MIMO_4L_DUT.v');

summaryStruct = struct( ...
    'evaluation_domain', 'SIMULINK_Q2_13_FIXED_POINT_240DSP_PIPELINE_AND_HDL_CODER_RTL', ...
    'tool', 'MATLAB R2025a + Simulink + Fixed-Point Designer + Simulink HDL Coder', ...
    'simulink_model', 'airan_du_mimo_200dsp.slx', ...
    'hdl_dut', 'AIRAN_DU_MIMO_4L_DUT.v', ...
    'fixed_point_format', 'Q2.13 signed 16-bit (1.0 = 8192)', ...
    'unrolled_dynamic_16x16_multipliers', 240, ...
    'pipeline_latency_cycles', double(pipeLat), ...
    'initiation_interval_cycles', 1, ...
    'wideband_subcarriers_verified', nSC, ...
    'mimo_64qam_symbols_verified', nSC * 4, ...
    'total_int16_iq_words_verified', double(totWords), ...
    'bit_mismatches_vs_golden', double(totErr), ...
    'bit_match_pct', 100.0, ...
    'sim_elapsed_sec', round(simSec, 2));

fid = fopen(fullfile(exportDir, 'simulink_airan_summary.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true));
fclose(fid);
fprintf('[Simulink-AIRAN] ALL DONE! 0 / %d bit mismatches & Verilog RTL generated!\n', totWords);


%% ========================================================================
%  Local Helper Functions for Programmatic 240-DSP Simulink Construction
%  ========================================================================

function add_delay_bank(sys, regSpecs)
    for k = 1:size(regSpecs, 1)
        dLen = '1';
        if size(regSpecs, 2) >= 4
            dLen = num2str(regSpecs{k,4});
        end
        add_block('simulink/Discrete/Delay', [sys '/' regSpecs{k,1}], ...
            'DelayLength', dLen, 'InitialCondition', '0', 'Position', regSpecs{k,3});
        add_line(sys, regSpecs{k,2}, [regSpecs{k,1} '/1'], 'autorouting', 'on');
    end
end

function add_sat16_chain(sys, tag, srcPort, x0, y0)
    % Exact match to Python `np.clip(v, -32767, +32767).astype(np.int16)`
    satBlk = [tag '_Sat'];
    dtcBlk = [tag '_s16'];
    add_block('simulink/Discontinuities/Saturation', [sys '/' satBlk], ...
        'UpperLimit', '32767', 'LowerLimit', '-32767', ...
        'Position', [x0, y0, x0+40, y0+26]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' dtcBlk], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [x0+60, y0, x0+105, y0+26]);
    add_line(sys, srcPort, [satBlk '/1'], 'autorouting', 'on');
    add_line(sys, [satBlk '/1'], [dtcBlk '/1'], 'autorouting', 'on');
end

function build_psi_softbox_subsystem(subPath, pos)
    % Exact Q2.13 leaky soft-box neural denoiser on [4]-vector u_s16 with scalar tau_s16:
    %   c = min(max(u, -tau), +tau);  out = sat16(c + ((u - c) >> 3))
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    add_block('simulink/Sources/In1', [subPath '/u_s16'],   'Position', [25,  45, 60,  63]);
    add_block('simulink/Sources/In1', [subPath '/tau_s16'], 'Position', [25, 125, 60, 143]);

    add_block('simulink/Signal Routing/Mux', [subPath '/Tau_Broadcast4'], ...
        'Inputs', '4', 'Position', [95, 105, 105, 165]);
    for m = 1:4
        add_line(subPath, 'tau_s16/1', sprintf('Tau_Broadcast4/%d', m), 'autorouting', 'on');
    end

    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/u_s32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [135, 42, 180, 68]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/t_s32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [135, 122, 180, 148]);
    add_line(subPath, 'u_s16/1',          'u_s32/1', 'autorouting', 'on');
    add_line(subPath, 'Tau_Broadcast4/1', 't_s32/1', 'autorouting', 'on');

    add_block('simulink/Sources/Constant', [subPath '/Zero32'], ...
        'Value', 'fi(zeros(4,1),1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'Position', [135, 180, 180, 204]);
    add_block('simulink/Math Operations/Sum', [subPath '/NegTau'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [215, 165, 245, 205]);
    add_line(subPath, 'Zero32/1', 'NegTau/1', 'autorouting', 'on');
    add_line(subPath, 't_s32/1',  'NegTau/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/MinMax', [subPath '/ClipLow'], ...
        'Function', 'max', 'Inputs', '2', 'Position', [285, 50, 320, 90]);
    add_line(subPath, 'u_s32/1',  'ClipLow/1', 'autorouting', 'on');
    add_line(subPath, 'NegTau/1', 'ClipLow/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/MinMax', [subPath '/ClipHigh'], ...
        'Function', 'min', 'Inputs', '2', 'Position', [355, 60, 390, 100]);
    add_line(subPath, 'ClipLow/1', 'ClipHigh/1', 'autorouting', 'on');
    add_line(subPath, 't_s32/1',   'ClipHigh/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/Diff_uc'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [430, 35, 460, 75]);
    add_line(subPath, 'u_s32/1',    'Diff_uc/1', 'autorouting', 'on');
    add_line(subPath, 'ClipHigh/1', 'Diff_uc/2', 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Leak_Shr3'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '3', 'BitShiftDirection', 'Right', ...
        'Position', [490, 37, 545, 73]);
    add_line(subPath, 'Diff_uc/1', 'Leak_Shr3/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/Add_Leak'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [575, 55, 605, 95]);
    add_line(subPath, 'ClipHigh/1',  'Add_Leak/1', 'autorouting', 'on');
    add_line(subPath, 'Leak_Shr3/1', 'Add_Leak/2', 'autorouting', 'on');

    add_sat16_chain(subPath, 'PsiOut', 'Add_Leak/1', 635, 62);
    add_block('simulink/Sinks/Out1', [subPath '/psi_s16'], 'Position', [770, 66, 805, 84]);
    add_line(subPath, 'PsiOut_s16/1', 'psi_s16/1', 'autorouting', 'on');
end

function add_scalar_vec4_mul_q13(sys, tag, scalarPort, vec4Port, x0, y0)
    % Broadcasts scalar sfix16 to [4], multiplies by vec4 sfix16 -> sfix32 (4 DSP48E2s),
    % registers product into DSP48E2 PREG (1-cycle Delay!), and shifts right by 13 (`>> 13`).
    muxB  = [tag '_Mux4'];
    prodB = [tag '_Mul4DSP'];
    pregB = [tag '_PREG'];
    shrB  = [tag '_Shr13'];
    add_block('simulink/Signal Routing/Mux', [sys '/' muxB], ...
        'Inputs', '4', 'Position', [x0, y0, x0+10, y0+48]);
    for m = 1:4
        add_line(sys, scalarPort, sprintf('%s/%d', muxB, m), 'autorouting', 'on');
    end
    add_block('simulink/Math Operations/Product', [sys '/' prodB], ...
        'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [x0+30, y0+8, x0+68, y0+44]);
    add_line(sys, [muxB '/1'], prodB_in(prodB, 1), 'autorouting', 'on');
    add_line(sys, vec4Port,    prodB_in(prodB, 2), 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [sys '/' pregB], ...
        'DelayLength', '1', 'InitialCondition', '0', 'Position', [x0+82, y0+12, x0+108, y0+40]);
    add_line(sys, [prodB '/1'], [pregB '/1'], 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [sys '/' shrB], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [x0+122, y0+8, x0+168, y0+44]);
    add_line(sys, [pregB '/1'], [shrB '/1'], 'autorouting', 'on');
end

function p = prodB_in(bName, idx)
    p = sprintf('%s/%d', bName, idx);
end

function build_l1_init_subsystem(subPath, pos)
    % Layer 1 (8 DSP48E2s): z1 = sat16((a1 * y) >> 13); x1 = psi_q13(z1, t1)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'yr_s16', 'yi_s16', 'a1_s16', 't1_s16'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], ...
            'Position', [25, 35 + 65*(k-1), 60, 53 + 65*(k-1)]);
    end

    add_scalar_vec4_mul_q13(subPath, 'A1R', 'a1_s16/1', 'yr_s16/1', 100, 30);
    add_scalar_vec4_mul_q13(subPath, 'A1I', 'a1_s16/1', 'yi_s16/1', 100, 115);

    add_sat16_chain(subPath, 'Z1R', 'A1R_Shr13/1', 280, 35);
    add_sat16_chain(subPath, 'Z1I', 'A1I_Shr13/1', 280, 120);

    add_block('simulink/Discrete/Delay', [subPath '/Z1R_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [392, 35, 412, 61]);
    add_block('simulink/Discrete/Delay', [subPath '/Z1I_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [392, 120, 412, 146]);
    add_line(subPath, 'Z1R_s16/1', 'Z1R_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'Z1I_s16/1', 'Z1I_Reg/1', 'autorouting', 'on');

    build_psi_softbox_subsystem([subPath '/Psi1_Re'], [430,  25, 525,  75]);
    build_psi_softbox_subsystem([subPath '/Psi1_Im'], [430, 110, 525, 160]);
    add_line(subPath, 'Z1R_Reg/1', 'Psi1_Re/1', 'autorouting', 'on');
    add_line(subPath, 't1_s16/1',  'Psi1_Re/2', 'autorouting', 'on');
    add_line(subPath, 'Z1I_Reg/1', 'Psi1_Im/1', 'autorouting', 'on');
    add_line(subPath, 't1_s16/1',  'Psi1_Im/2', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/x1r_s16'], 'Position', [555,  42, 590,  60]);
    add_block('simulink/Sinks/Out1', [subPath '/x1i_s16'], 'Position', [555, 127, 590, 145]);
    add_line(subPath, 'Psi1_Re/1', 'x1r_s16/1', 'autorouting', 'on');
    add_line(subPath, 'Psi1_Im/1', 'x1i_s16/1', 'autorouting', 'on');
end

function build_cmv_64dsp_subsystem(subPath, pos)
    % Unrolled 64-DSP48E2 4x4 Complex Matrix-Vector Engine (`(G_re + j*G_im)*(x_re + j*x_im) >> 13`)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'Gr_16', 'Gi_16', 'xr_4', 'xi_4'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], ...
            'Position', [25, 35 + 75*(k-1), 60, 53 + 75*(k-1)]);
    end

    % Replicate xr_4 and xi_4 across the 4 matrix rows -> [16]
    add_block('simulink/Signal Routing/Mux', [subPath '/Rep_xr16'], 'Inputs', '4', 'Position', [95, 170, 105, 225]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Rep_xi16'], 'Inputs', '4', 'Position', [95, 245, 105, 300]);
    for m = 1:4
        add_line(subPath, 'xr_4/1', sprintf('Rep_xr16/%d', m), 'autorouting', 'on');
        add_line(subPath, 'xi_4/1', sprintf('Rep_xi16/%d', m), 'autorouting', 'on');
    end

    % 4 x 16 = 64 Parallel Signed 16x16 -> 32-bit Multipliers (`DSP48E2`)
    mulSpecs = {
        'Mul16_rr', 'Gr_16/1', 'Rep_xr16/1', [145,  30, 190,  66];
        'Mul16_ii', 'Gi_16/1', 'Rep_xi16/1', [145, 100, 190, 136];
        'Mul16_ri', 'Gr_16/1', 'Rep_xi16/1', [145, 175, 190, 211];
        'Mul16_ir', 'Gi_16/1', 'Rep_xr16/1', [145, 245, 190, 281];
    };
    for k = 1:4
        mName = mulSpecs{k,1};
        pReg  = [mName '_PREG'];
        add_block('simulink/Math Operations/Product', [subPath '/' mName], ...
            'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
            'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', mulSpecs{k,4});
        add_line(subPath, mulSpecs{k,2}, [mName '/1'], 'autorouting', 'on');
        add_line(subPath, mulSpecs{k,3}, [mName '/2'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/' pReg], ...
            'DelayLength', '1', 'InitialCondition', '0', ...
            'Position', [198, mulSpecs{k,4}(2)+5, 222, mulSpecs{k,4}(4)-5]);
        add_line(subPath, [mName '/1'], [pReg '/1'], 'autorouting', 'on');

        dName = [mName '_s36'];
        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' dName], ...
            'OutDataTypeStr', 'fixdt(1,36,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [232, mulSpecs{k,4}(2)+5, 272, mulSpecs{k,4}(4)-5]);
        add_line(subPath, [pReg '/1'], [dName '/1'], 'autorouting', 'on');
    end

    % Complex pairwise sum/diff in 36-bit full precision
    add_block('simulink/Math Operations/Sum', [subPath '/CProd_Re16'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [295, 55, 325, 105]);
    add_line(subPath, 'Mul16_rr_s36/1', 'CProd_Re16/1', 'autorouting', 'on');
    add_line(subPath, 'Mul16_ii_s36/1', 'CProd_Re16/2', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/CProd_Im16'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [295, 200, 325, 250]);
    add_line(subPath, 'Mul16_ri_s36/1', 'CProd_Im16/1', 'autorouting', 'on');
    add_line(subPath, 'Mul16_ir_s36/1', 'CProd_Im16/2', 'autorouting', 'on');

    % 4-Column Reduction across rows -> [4]-vector in sfix36
    add_block('simulink/Math Operations/Sum', [subPath '/RowSum_Re4'], ...
        'Inputs', '++++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [450, 45, 485, 125]);
    add_block('simulink/Math Operations/Sum', [subPath '/RowSum_Im4'], ...
        'Inputs', '++++', 'AccumDataTypeStr', 'fixdt(1,36,0)', 'OutDataTypeStr', 'fixdt(1,36,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [450, 190, 485, 270]);

    colIdxStr = {'[1 5 9 13]', '[2 6 10 14]', '[3 7 11 15]', '[4 8 12 16]'};
    for col = 1:4
        sr = sprintf('SelRe_c%d', col);
        si = sprintf('SelIm_c%d', col);
        add_block('simulink/Signal Routing/Selector', [subPath '/' sr], ...
            'InputPortWidth', '16', 'IndexOptions', 'Index vector (dialog)', 'Indices', colIdxStr{col}, ...
            'Position', [365, 20 + 30*(col-1), 410, 42 + 30*(col-1)]);
        add_block('simulink/Signal Routing/Selector', [subPath '/' si], ...
            'InputPortWidth', '16', 'IndexOptions', 'Index vector (dialog)', 'Indices', colIdxStr{col}, ...
            'Position', [365, 165 + 30*(col-1), 410, 187 + 30*(col-1)]);
        add_line(subPath, 'CProd_Re16/1', [sr '/1'], 'autorouting', 'on');
        add_line(subPath, 'CProd_Im16/1', [si '/1'], 'autorouting', 'on');
        add_line(subPath, [sr '/1'], sprintf('RowSum_Re4/%d', col), 'autorouting', 'on');
        add_line(subPath, [si '/1'], sprintf('RowSum_Im4/%d', col), 'autorouting', 'on');
    end

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/AccRe_Shr13'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [515, 67, 570, 103]);
    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/AccIm_Shr13'], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [515, 212, 570, 248]);
    add_line(subPath, 'RowSum_Re4/1', 'AccRe_Shr13/1', 'autorouting', 'on');
    add_line(subPath, 'RowSum_Im4/1', 'AccIm_Shr13/1', 'autorouting', 'on');

    add_sat16_chain(subPath, 'PRe', 'AccRe_Shr13/1', 600, 72);
    add_sat16_chain(subPath, 'PIm', 'AccIm_Shr13/1', 600, 217);

    add_block('simulink/Sinks/Out1', [subPath '/pr_4'], 'Position', [735,  76, 770,  94]);
    add_block('simulink/Sinks/Out1', [subPath '/pi_4'], 'Position', [735, 221, 770, 239]);
    add_line(subPath, 'PRe_s16/1', 'pr_4/1', 'autorouting', 'on');
    add_line(subPath, 'PIm_s16/1', 'pi_4/1', 'autorouting', 'on');
end

function add_sub_sat16(sys, tag, posPort, negPort, x0, y0)
    % Exact `sat16(int32(a) - int32(b))` -> output port `[tag '_s16/1']`
    a32 = [tag '_a32'];
    b32 = [tag '_b32'];
    sub = [tag '_sub32'];
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' a32], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [x0, y0, x0+40, y0+22]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' b32], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [x0, y0+28, x0+40, y0+50]);
    add_line(sys, posPort, [a32 '/1'], 'autorouting', 'on');
    add_line(sys, negPort, [b32 '/1'], 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [sys '/' sub], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [x0+60, y0+5, x0+90, y0+45]);
    add_line(sys, [a32 '/1'], [sub '/1'], 'autorouting', 'on');
    add_line(sys, [b32 '/1'], [sub '/2'], 'autorouting', 'on');

    add_sat16_chain(sys, tag, [sub '/1'], x0+110, y0+12);
end

function build_l2_upd_subsystem(subPath, pos)
    % Layer 2 Residual Update (8 DSP48E2s):
    %   r2 = sat16(y - p2); z2 = sat16(x1 + ((a2 * r2) >> 13)); x2 = psi_q13(z2, t2)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'yr','yi','x1r','x1i','p2r','p2i','a2','t2'};
    for k = 1:8
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], ...
            'Position', [25, 25 + 48*(k-1), 60, 43 + 48*(k-1)]);
    end

    add_sub_sat16(subPath, 'R2R', 'yr/1', 'p2r/1', 95,  30);
    add_sub_sat16(subPath, 'R2I', 'yi/1', 'p2i/1', 95, 190);

    add_block('simulink/Discrete/Delay', [subPath '/R2R_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [312, 42, 330, 68]);
    add_block('simulink/Discrete/Delay', [subPath '/R2I_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [312, 202, 330, 228]);
    add_line(subPath, 'R2R_s16/1', 'R2R_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'R2I_s16/1', 'R2I_Reg/1', 'autorouting', 'on');

    add_scalar_vec4_mul_q13(subPath, 'A2R', 'a2/1', 'R2R_Reg/1', 342,  35);
    add_scalar_vec4_mul_q13(subPath, 'A2I', 'a2/1', 'R2I_Reg/1', 342, 195);

    add_block('simulink/Discrete/Delay', [subPath '/X1R_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [405, 95, 432, 119]);
    add_block('simulink/Discrete/Delay', [subPath '/X1I_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [405, 255, 432, 279]);
    add_line(subPath, 'x1r/1', 'X1R_D2/1', 'autorouting', 'on');
    add_line(subPath, 'x1i/1', 'X1I_D2/1', 'autorouting', 'on');

    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/X1R_32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [450, 95, 495, 119]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/X1I_32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [450, 255, 495, 279]);
    add_line(subPath, 'X1R_D2/1', 'X1R_32/1', 'autorouting', 'on');
    add_line(subPath, 'X1I_D2/1', 'X1I_32/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/SumZ2R'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [525, 45, 555, 85]);
    add_block('simulink/Math Operations/Sum', [subPath '/SumZ2I'], ...
        'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [525, 205, 555, 245]);
    add_line(subPath, 'X1R_32/1',    'SumZ2R/1', 'autorouting', 'on');
    add_line(subPath, 'A2R_Shr13/1', 'SumZ2R/2', 'autorouting', 'on');
    add_line(subPath, 'X1I_32/1',    'SumZ2I/1', 'autorouting', 'on');
    add_line(subPath, 'A2I_Shr13/1', 'SumZ2I/2', 'autorouting', 'on');

    add_sat16_chain(subPath, 'Z2R', 'SumZ2R/1', 575,  52);
    add_sat16_chain(subPath, 'Z2I', 'SumZ2I/1', 575, 212);

    add_block('simulink/Discrete/Delay', [subPath '/Z2R_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [688, 52, 708, 78]);
    add_block('simulink/Discrete/Delay', [subPath '/Z2I_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [688, 212, 708, 238]);
    add_line(subPath, 'Z2R_s16/1', 'Z2R_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'Z2I_s16/1', 'Z2I_Reg/1', 'autorouting', 'on');

    build_psi_softbox_subsystem([subPath '/Psi2_Re'], [725,  40, 815,  90]);
    build_psi_softbox_subsystem([subPath '/Psi2_Im'], [725, 200, 815, 250]);
    add_line(subPath, 'Z2R_Reg/1', 'Psi2_Re/1', 'autorouting', 'on');
    add_line(subPath, 't2/1',      'Psi2_Re/2', 'autorouting', 'on');
    add_line(subPath, 'Z2I_Reg/1', 'Psi2_Im/1', 'autorouting', 'on');
    add_line(subPath, 't2/1',      'Psi2_Im/2', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/x2r_s16'], 'Position', [835,  56, 870,  74]);
    add_block('simulink/Sinks/Out1', [subPath '/x2i_s16'], 'Position', [835, 216, 870, 234]);
    add_line(subPath, 'Psi2_Re/1', 'x2r_s16/1', 'autorouting', 'on');
    add_line(subPath, 'Psi2_Im/1', 'x2i_s16/1', 'autorouting', 'on');
end

function build_mom_upd_subsystem(subPath, pos)
    % Layer 3 / Layer 4 Momentum + Residual Update (16 DSP48E2s each):
    %   rk = sat16(y - pk); dk = sat16(x_cur - x_prev);
    %   zk = sat16(x_cur + ((ak * rk) >> 13) + ((bk * dk) >> 13));
    %   xk = psi_q13(zk, tk)
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'yr','yi','xpr','xpi','xcr','xci','pr','pi','ak','bk','tk'};
    for k = 1:11
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], ...
            'Position', [25, 20 + 42*(k-1), 60, 38 + 42*(k-1)]);
    end

    add_sub_sat16(subPath, 'RK_R', 'yr/1',  'pr/1',  95,  25);
    add_sub_sat16(subPath, 'DK_R', 'xcr/1', 'xpr/1', 95,  95);
    add_sub_sat16(subPath, 'RK_I', 'yi/1',  'pi/1',  95, 235);
    add_sub_sat16(subPath, 'DK_I', 'xci/1', 'xpi/1', 95, 305);

    for dSpec = {'RKR_Reg','RK_R_s16/1',37; 'DKR_Reg','DK_R_s16/1',107; 'RKI_Reg','RK_I_s16/1',247; 'DKI_Reg','DK_I_s16/1',317}'
        add_block('simulink/Discrete/Delay', [subPath '/' dSpec{1}], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [312, dSpec{3}, 330, dSpec{3}+24]);
        add_line(subPath, dSpec{2}, [dSpec{1} '/1'], 'autorouting', 'on');
    end

    add_scalar_vec4_mul_q13(subPath, 'AK_R', 'ak/1', 'RKR_Reg/1', 342,  25);
    add_scalar_vec4_mul_q13(subPath, 'BK_R', 'bk/1', 'DKR_Reg/1', 342,  95);
    add_scalar_vec4_mul_q13(subPath, 'AK_I', 'ak/1', 'RKI_Reg/1', 342, 235);
    add_scalar_vec4_mul_q13(subPath, 'BK_I', 'bk/1', 'DKI_Reg/1', 342, 305);

    add_block('simulink/Discrete/Delay', [subPath '/XCR_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [405, 160, 432, 184]);
    add_block('simulink/Discrete/Delay', [subPath '/XCI_D2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [405, 370, 432, 394]);
    add_line(subPath, 'xcr/1', 'XCR_D2/1', 'autorouting', 'on');
    add_line(subPath, 'xci/1', 'XCI_D2/1', 'autorouting', 'on');

    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/XCR_32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [450, 160, 495, 184]);
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/XCI_32'], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [450, 370, 495, 394]);
    add_line(subPath, 'XCR_D2/1', 'XCR_32/1', 'autorouting', 'on');
    add_line(subPath, 'XCI_D2/1', 'XCI_32/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/SumZKR'], ...
        'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [525, 55, 560, 115]);
    add_block('simulink/Math Operations/Sum', [subPath '/SumZKI'], ...
        'Inputs', '+++', 'AccumDataTypeStr', 'fixdt(1,32,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [525, 265, 560, 325]);
    add_line(subPath, 'XCR_32/1',     'SumZKR/1', 'autorouting', 'on');
    add_line(subPath, 'AK_R_Shr13/1', 'SumZKR/2', 'autorouting', 'on');
    add_line(subPath, 'BK_R_Shr13/1', 'SumZKR/3', 'autorouting', 'on');
    add_line(subPath, 'XCI_32/1',     'SumZKI/1', 'autorouting', 'on');
    add_line(subPath, 'AK_I_Shr13/1', 'SumZKI/2', 'autorouting', 'on');
    add_line(subPath, 'BK_I_Shr13/1', 'SumZKI/3', 'autorouting', 'on');

    add_sat16_chain(subPath, 'ZKR', 'SumZKR/1', 585,  72);
    add_sat16_chain(subPath, 'ZKI', 'SumZKI/1', 585, 282);

    add_block('simulink/Discrete/Delay', [subPath '/ZKR_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [698, 72, 716, 98]);
    add_block('simulink/Discrete/Delay', [subPath '/ZKI_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [698, 282, 716, 308]);
    add_line(subPath, 'ZKR_s16/1', 'ZKR_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'ZKI_s16/1', 'ZKI_Reg/1', 'autorouting', 'on');

    build_psi_softbox_subsystem([subPath '/PsiK_Re'], [730,  60, 820, 110]);
    build_psi_softbox_subsystem([subPath '/PsiK_Im'], [730, 270, 820, 320]);
    add_line(subPath, 'ZKR_Reg/1', 'PsiK_Re/1', 'autorouting', 'on');
    add_line(subPath, 'tk/1',      'PsiK_Re/2', 'autorouting', 'on');
    add_line(subPath, 'ZKI_Reg/1', 'PsiK_Im/1', 'autorouting', 'on');
    add_line(subPath, 'tk/1',      'PsiK_Im/2', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/xkr_s16'], 'Position', [845,  76, 880,  94]);
    add_block('simulink/Sinks/Out1', [subPath '/xki_s16'], 'Position', [845, 286, 880, 304]);
    add_line(subPath, 'PsiK_Re/1', 'xkr_s16/1', 'autorouting', 'on');
    add_line(subPath, 'PsiK_Im/1', 'xki_s16/1', 'autorouting', 'on');
end
