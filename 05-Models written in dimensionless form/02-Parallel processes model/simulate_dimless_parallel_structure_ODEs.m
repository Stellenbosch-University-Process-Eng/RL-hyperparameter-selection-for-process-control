%% Script used to simulate the step response a set of two coupled ODEs
%% that are used to simulate an inverse response without introducing da/dt
%% as an additional action in the dynamic model.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clearvars -except ans;%close all;

%% define model gains
param.K_1 = -1;%-5;
param.K_2 = 6;
param.tau_1 = 5; %10;
param.tau_2 = 5; %100;
param.dead_time = 0;%500;

%% calculate derived process parameters (gain of overall transfer function and zero location)
% param.Kp = (param.K3 + param.K1*param.K8)/(1 - param.K1*param.K6);
% param.xi = ( (param.tau_A + param.tau_T)/(1 - param.K1*param.K6) )/( 2*sqrt(param.tau_A*param.tau_T/( 1 - param.K1*param.K6 )) );
% param.tau_z = -1*(param.K3 + param.K1*param.K8)/( param.K3*param.tau_T );
% 
% param.scale_Kp = 1/param.Kp;

param.Kp = ( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) )/param.tau_1;
param.tau_z = param.tau_1*( param.K_1*param.tau_2 + param.K_2*param.tau_1 )/( param.K_1*param.tau_2 + param.K_2*param.tau_1 + param.K_1*(param.tau_1 - param.tau_2) );

param.char_time = param.dead_time + param.tau_1 + param.tau_2 - param.tau_z;

param.tau_z_dimless = param.tau_z/param.char_time;
param.zero_location = -1/param.tau_z_dimless;

param.scale_Kp = 1/param.Kp;

param.Dimless_dead_time = param.dead_time/param.char_time;

%% define model input
step_time = 10;
a = @(t) 0 + 1*(t>step_time);

%% initial conditions
S0 = zeros(2,1);

%% solve the model equations
tspan = linspace(0,50,1000);
[t,model_output] = ode45(@(t,y) Dimless_ODE_set_parallel_structure(t,y,param,a),tspan,S0);

model_output(:,1) = param.scale_Kp*model_output(:,1);

dY_scaled_dt = diff(model_output(:,1))./diff(t);

%% plots
subplot(1,2,1)
plot(tspan,model_output(:,1),'g:','LineWidth',2); hold on;
set(gca,'FontSize',20);
xlabel('Time'); ylabel('y(t)');
xline(step_time,'k--');

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel('Time'); ylabel('a(t)');

set(gcf,'Color','w');