%% Script used to simulate the step response of a first-order transfer function
%% model by solving the corresponding first-order ODE.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clear;

%% define parameters
param.fraction_dead_time = 0.9;
param.Kp = 1;
param.tau = 10;
param.dead_time = param.fraction_dead_time*param.tau/(1-param.fraction_dead_time);

param.char_time = param.tau + param.dead_time;
param.Dimless_dead_time = param.dead_time/(param.tau + param.dead_time);

%% define model input
step_time = 0;
a = @(t) 0 + 1*(t>step_time);

%% initial conditions
S0 = 0;

%% solve the model equation
tspan = linspace(0,50,10000);
[~,model_output] = ode45(@(t,y) dimless_ODE_first_order_tf(t,y,param,a),tspan,S0);
Reward_signal = -1.*(1-model_output(:,1)).^2; % reward signal for step response with SP = 1
Reward_gradient = -2.*(1-model_output(:,1));  % gradient of reward signal

%% plots
subplot(2,2,1)
plot(tspan,model_output(:,1),'k-','LineWidth',2); hold on;
set(gca,'FontSize',20);
% xline(step_time,'k--','LineWidth',2);
xlabel("t'(-)"); ylabel("CV(t')"); xlim([0;10]); ylim([0,1.01]);
set(gcf,'Color','w');

subplot(2,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel("t'(-)"); ylabel("a(t')");

set(gcf,'Color','w');

subplot(2,2,3)
% visualise reward signal
plot(tspan,Reward_signal,'k-','LineWidth',2);
set(gca,'FontSize',20); set(gcf,'Color','w');
ylabel('R(-)'); xlabel("t'(-)");
xlim([0;10]); ylim([-2,0.01]);
hold on;

subplot(2,2,4)
% visualize gradient of reward signal
plot(tspan,Reward_gradient,'k-','LineWidth',2);
set(gca,'FontSize',20); set(gcf,'Color','w');
ylabel('dR/dE (-)'); xlabel("t'(-)");
xlim([0;10]); ylim([-2,0.01]);
hold on;