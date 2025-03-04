%% Script used to simulate the step response of a first-order transfer function
%% model by solving the corresponding first-order ODE.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clear;%close all;

%% define parameters
% dynamic model's parameters
param.Kp = 1;
param.xi = 0.5;
param.Dimless_dead_time = 0; 

param.t_63 = 1; % characteristic time

param.g = @(xi) -(1/xi).*log((1-0.63).*sqrt(1-xi.^2));

param.phi_1 = ( param.t_63 - param.Dimless_dead_time )/param.g(param.xi);

%% define model input
step_time = 10;
a = @(t) 0 + 1*(t>step_time);

%% initial conditions
S0 = [0,0]';

%% solve the model equation
tspan = linspace(0,50,10000);
[~,model_output] = ode45(@(t,y) dimless_ODE_second_order_tf(t,y,param,a),tspan,S0);

%% plots
subplot(1,2,1)
plot(tspan,model_output(:,1),'k--','LineWidth',2);
set(gca,'FontSize',20);
xline(step_time,'k--','LineWidth',2);
xlabel("t'(-)"); ylabel("y(t')");

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel("t'(-)"); ylabel("a(t')");

set(gcf,'Color','w');