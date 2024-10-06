%% Code used to tune a PID controller for the process model comprising of two
%% parallel first-order processes.
%% Name: Edward Bras
%% Date: 2024-09-04
clc;clear;close all;

% model parameters
param.K1 = -1;
param.K3 = 1;
param.tau_A = 10;

param.K6 = 0;
param.K8 = 8; %1.3;%1.1;%1.5;%-2;%1.2;%0;%-2;
param.tau_T = 10;

% controller tuning (DS-d tuning method)
param.tau_c_setting = 10; %0.48;

param.Kp = (param.K3 + param.K1*param.K8)/(1 - param.K1*param.K6);

param.tau = sqrt(param.tau_A*param.tau_T/(1-param.K1*param.K6));

% Calculate damping coefficient
damping_num = (param.tau_A + param.tau_T)/(1 - param.K1*param.K6);
damping_den = 2*sqrt(param.tau_A*param.tau_T/( 1 - param.K1*param.K6 ));
xi = damping_num/damping_den;

% calculate term multiplied with s in numerator of overall transfer function
s_coeff = param.K3*param.tau_T/(param.K3 + param.K1*param.K8);

% calculate overall process gain
Kp = (param.K3 + param.K1*param.K8)/(1 - param.K1*param.K6);

% Calculate tuning constants for PID control using DS-d tuning relations
% as these are not set up for RHP zeros specifically.
param.tau_t_A = param.K3*param.tau_T/(param.K3 + param.K1*param.K8); % this is the coefficient in front of the s in the numerator of the transfer function
param.tau_2 = ( ( (param.tau_A + param.tau_T)/( 1-param.K1*param.K6 ) ) + sqrt( ( (param.tau_A + param.tau_T)/( 1-param.K1*param.K6 ) )^2 - 4*(param.tau_A*param.tau_T)/(1-param.K1*param.K6) ) )/2;
param.tau_1 = ( (param.tau_A*param.tau_T)/(1-param.K1*param.K6) )/param.tau_2;

param.K_Kc_numerator = @(tau_c) 3.*tau_c.^2*param.tau_t_A + (param.tau_1*param.tau_2 - ( param.tau_1 + param.tau_2 )*param.tau_t_A).*(3.*tau_c - param.tau_t_A) - tau_c.^3;
param.K_Kc_denominator = @(tau_c) ( tau_c - param.tau_t_A ).^3;
param.K_Kc = @(tau_c) param.K_Kc_numerator(tau_c)./param.K_Kc_denominator(tau_c);

param.TI_numerator = @(tau_c) param.K_Kc_numerator(tau_c);
param.TI_denominator = @(tau_c) param.tau_1*param.tau_2 - ( param.tau_1 + param.tau_2 - param.tau_t_A )*param.tau_t_A;

param.Td_numerator = @(tau_c) ( param.tau_t_A - param.tau_1 - param.tau_2 )*tau_c.^3 + 3.*tau_c.^2*param.tau_1*param.tau_2 - param.tau_1*param.tau_2*param.tau_t_A*(3.*tau_c - param.tau_t_A);
param.Td_denominator = @(tau_c) 3.*tau_c.^2*param.tau_t_A + ( param.tau_1*param.tau_2 - ( param.tau_1 + param.tau_2 )*param.tau_t_A )*( 3.*tau_c - param.tau_t_A ) - tau_c.^3;

param.Kc = @(tau_c) param.K_Kc(tau_c)/Kp;%0.01; % PID controller gain
param.TI = @(tau_c) param.TI_numerator(tau_c)./param.TI_denominator(tau_c);%0.1; % PID controller integral time
param.Td = @(tau_c) param.Td_numerator(tau_c)./param.Td_denominator(tau_c);%10; % PID controller derivative time
param.PID_bias = 0; % controller bias

param.Kc_setting = 0.001;%param.Kc(param.tau_c_setting);
param.TI_setting = 1;%0.1;%param.TI(param.tau_c_setting);
param.Td_setting = param.Td(param.tau_c_setting);

%% visualise the effects of changing the desired closed-loop time constant
low_tau_c = 0;
high_tau_c = 100;
tau_cc = linspace(low_tau_c,high_tau_c,1000);

subplot(2,2,1)
plot(tau_cc,param.Kc(tau_cc),'LineWidth',2);
% ylim([0,10]); xlim([0,2]);
xlabel('\tau_c'); ylabel('K_c');
yline(0,'k--','LineWidth',2);

set(gca,'FontSize',20);

subplot(2,2,2)
plot(tau_cc,param.TI(tau_cc),'LineWidth',2);
% ylim([0,10]); xlim([0,2]);
xlabel('\tau_c'); ylabel('T_I');
yline(0,'k--','LineWidth',2);

set(gca,'FontSize',20);

subplot(2,2,3)
plot(tau_cc,param.Td(tau_cc),'LineWidth',2);
% ylim([0,100]); xlim([low_tau_c,high_tau_c]);
xlabel('\tau_c'); ylabel('T_d');
yline(0,'k--','LineWidth',2);

set(gca,'FontSize',20);

set(gcf,'Color','w');