clc;clear;
%%
% define model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; % fraction time constant one

param.phi_3 = -0.6;   % set fraction lead time constant

param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + param.phi_3; % calculate fraction time constant two

param.zero_location = -1/param.phi_3; % location of zero in overall transfer function

param.K_1 = (param.phi_3 - param.phi_1)/(param.phi_2 - param.phi_1); % gain of parallel process 1
param.K_2 = 1 - param.K_1; % gain of parallel process 2

param.Kp = param.K_1 + param.K_2; % overall process gain

%% PID controller tuning parameters
% IMC PID tuning parameters
param.tau_c = 1; % desired closed-loop time constant

param.Kc = 0.1;%(1/param.Kp)*(param.phi_1 + param.phi_2 - param.phi_3)/(param.tau_c + param.phi_0);
param.TI = 0.15;%param.phi_1 + param.phi_2 - param.phi_3;
param.Td = ( param.phi_1*param.phi_2 - (param.phi_1 + param.phi_2 - param.phi_3)*param.phi_3 )/( param.phi_1 + param.phi_2 - param.phi_3 );
param.PID_bias = 0;

%% G_cl(s) and first moment of response to unit impulse
A = param.Kc*param.Kp*param.Td*param.TI*param.phi_3;
B = param.Kc*param.Kp*( param.TI*param.phi_3 + param.Td*param.TI );
C = param.Kc*param.Kp*( param.phi_3 + param.TI );
D = param.Kc*param.Kp;

E = param.phi_1*param.phi_2*param.TI + param.Kc*param.Kp*param.Td*param.TI*param.phi_3;
F = param.TI*( param.phi_1 + param.phi_2 ) + param.Kc*param.Kp*( param.TI*param.phi_3 + param.Td*param.TI );
G = param.TI + param.Kc*param.Kp*( param.phi_3 + param.TI );
H = param.Kc*param.Kp;

% approximate closed-loop time constant
tauc = ( -1*C*H + D*G )/H^2;

% determine poles of closed-loop transfer function
Gcl_poles = roots([E,F,G,H]);