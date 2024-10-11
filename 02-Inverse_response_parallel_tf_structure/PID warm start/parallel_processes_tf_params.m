%% Parameters for simulink model of overall transfer function for the parallel processes model.
%% Name: Edward Bras
%% Date: 2024-10-09
clc;clear;close all;

param.Kp_explicit = 1;
param.tau_1 = 1;
param.tau_2 = 5;
param.dead_time = 0;

% gains for the sum of two first-order processes
param.K_1 = -0.7;%-10;
param.K_2 = 1;

param.Kp = ( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) )/param.tau_1;
param.tau_z = param.tau_1*( param.K_1*param.tau_2 + param.K_2*param.tau_1 )/( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) );

param.char_time = param.tau_1 + param.tau_2 - param.tau_z;

param.implicit_tau_z_dimless = param.tau_z/param.char_time;
param.implicit_zero_location = -1/param.implicit_tau_z_dimless;

param.scale_Kp = 1/param.Kp;

%% PID tuning parameters
param.Kc_setting = 0.1;%0.505;
param.TI_setting = 0.1;%0.872;
param.Td_setting = 0.204;