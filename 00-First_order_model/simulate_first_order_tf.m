%% Script used to simulate the step response of a first-order transfer function
%% model by solving the corresponding first-order ODE.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clear;close all;

%% define parameters
param.Kp = 1;
param.dead_time = 10;
param.tau = 2;

%% define model input
step_time = 10;
a = @(t) 0 + 1*(t>step_time);

%% initial conditions
S0 = 0;

%% solve the model equation
tspan = linspace(0,200,10000);
[~,model_output] = ode45(@(t,y) ODE_first_order_tf(t,y,param,a),tspan,S0);

%% plots
subplot(1,2,1)
plot(tspan,model_output(:,1),'k-','LineWidth',2);
set(gca,'FontSize',20);
xline(step_time,'k--','LineWidth',2);
xlabel('Time'); ylabel('y(t)');

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel('Time'); ylabel('a(t)');

set(gcf,'Color','w');