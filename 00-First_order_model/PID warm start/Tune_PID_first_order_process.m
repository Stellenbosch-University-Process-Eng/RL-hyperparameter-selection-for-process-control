%% Script used to tune a PID controller for the control of a process displaying
%% first-order-plus-time-delay dynamics.
%% Name: Edward Bras
%% Date: 2024-09-03
clc;clear;close all;

param.Simulink_dead_time_actual = 0;%1; % dead time actually present in the Simulink model

% dynamic model's parameters
param.Kp = 1;
param.dead_time = 1;%100;
param.tau = 50;%0.5;

% controller tuning (DS-d tuning method)
param.tau_c_setting = 0.7;%10; % desired closed-loop time constant

param.Kc_num = @(tau_c) ( 2*param.tau*param.dead_time + param.dead_time^2/2 )*( 3.*tau_c + param.dead_time/2 ) - 2.*tau_c.^3 - 3.*tau_c.^2*param.dead_time; % numerator for Kc calculation
param.Kc_den = @(tau_c) 2.*( tau_c + param.dead_time/2 ).^3;


param.TI_num = @(tau_c) param.Kc_num(tau_c);
param.TI_den = @(tau_c) ( 2*param.tau + param.dead_time )*param.dead_time;

param.Td_num = @(tau_c) 3.*tau_c.^2*param.tau*param.dead_time + ( (param.tau*param.dead_time^2)/2 ).*( 3.*tau_c + param.dead_time/2 ) - 2*( param.tau + param.dead_time ).*tau_c.^3;
param.Td_den = @(tau_c) ( 2*param.tau*param.dead_time + param.dead_time^2/2 )*( 3.*tau_c + param.dead_time/2 ) - 2.*tau_c.^3 - 3.*tau_c.^2*param.dead_time;

param.Kc = @(tau_c) (param.Kc_num(tau_c)./param.Kc_den(tau_c))/param.Kp; %-0.01; % PID controller gain
param.TI = @(tau_c) param.TI_num(tau_c)./param.TI_den(tau_c); %1; % PID controller integral time
param.Td = @(tau_c) param.Td_num(tau_c)./param.Td_den(tau_c); %1; % PID controller derivative time
param.PID_bias = 0; % controller bias

param.Kc_setting = param.Kc(param.tau_c_setting);
param.TI_setting = param.TI(param.tau_c_setting);
param.Td_setting = param.Td(param.tau_c_setting);

%% visualise the effects of changing the desired closed-loop time constant
low_tau_c = 0;
high_tau_c = 20;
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
ylim([0,100]); xlim([low_tau_c,high_tau_c]);
xlabel('\tau_c'); ylabel('T_d');
yline(0,'k--','LineWidth',2);

set(gca,'FontSize',20);

set(gcf,'Color','w');