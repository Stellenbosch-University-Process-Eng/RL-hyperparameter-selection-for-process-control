%% Script used to tune a PID controller for the control of a process displaying
%% second-order dynamics.
%% Name: Edward Bras
%% Date: 2024-09-03
clc;clear;close all;

% dynamic model's parameters
param.Kp = 1;
param.xi = 0.9;%1;
param.tau = 10;%50;

% controller tuning (DS-d tuning method)
param.tau_c_setting = 10;%70; % desired closed-loop time constant

param.Kc_num = @(tau_c) param.tau^2*3*tau_c - tau_c.^3;
param.Kc_den = @(tau_c) tau_c.^3;


param.TI_num = @(tau_c) param.Kc_num(tau_c);
param.TI_den = @(tau_c) param.tau^2;

param.Td_num = @(tau_c) 3*tau_c.^2*param.tau^2 - 2*param.xi*param.tau*tau_c.^3;
param.Td_den = @(tau_c) param.tau^2*3*tau_c - tau_c.^3;


param.Kc = @(tau_c) (param.Kc_num(tau_c)./param.Kc_den(tau_c))/param.Kp; % PID controller gain
param.TI = @(tau_c) param.TI_num(tau_c)./param.TI_den(tau_c); % PID controller integral time
param.Td = @(tau_c) param.Td_num(tau_c)./param.Td_den(tau_c); % PID controller derivative time
param.PID_bias = 0; % controller bias

param.Kc_setting = param.Kc(param.tau_c_setting);
param.TI_setting = param.TI(param.tau_c_setting);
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
ylim([0,100]); xlim([low_tau_c,high_tau_c]);
xlabel('\tau_c'); ylabel('T_d');
yline(0,'k--','LineWidth',2);

set(gca,'FontSize',20);

set(gcf,'Color','w');