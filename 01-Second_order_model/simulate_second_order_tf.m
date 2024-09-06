%% Script used to simulate the step response of a second-order transfer function
%% model by solving the ODE set describing the second-order dynamics.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clear;close all;

%% define parameters
param.Kp = 10;
param.xi = 1;
param.tau = 50;

%% define model input
a = @(t) 0 + 1*(t>10);

%% initial conditions
S0 = zeros(2,1);

%% solve the model equations
tspan = linspace(0,500,1000);
[~,model_output] = ode45(@(t,y) ODE_set_second_order_tf(t,y,param,a),tspan,S0);

%% plots
subplot(1,2,1)
plot(tspan,model_output(:,1),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel('Time'); ylabel('y(t)');

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel('Time'); ylabel('a(t)');

set(gcf,'Color','w');