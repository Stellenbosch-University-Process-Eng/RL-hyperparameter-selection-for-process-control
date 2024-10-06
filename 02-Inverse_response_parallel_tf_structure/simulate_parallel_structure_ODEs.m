%% Script used to simulate the step response a set of two coupled ODEs
%% that are used to simulate an inverse response without introducing da/dt
%% as an additional action in the dynamic model.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clearvars -except ans;close all;

%% define model gains
param.K1 = -1;
param.K3 = 1;
param.tau_A = 10;

param.K6 = 0;
param.K8 = 1.3;%2.04;%2.79;%3.53;%4.28;%5.02;%5.77;%6.51;%7.26;%8;
param.tau_T = 10;

%% calculate derived process parameters (damping coefficient, time constant, process gain, zero location)
param.Kp = (param.K3 + param.K1*param.K8)/(1 - param.K1*param.K6);
param.xi = ( (param.tau_A + param.tau_T)/(1 - param.K1*param.K6) )/( 2*sqrt(param.tau_A*param.tau_T/( 1 - param.K1*param.K6 )) );
param.tau_z = -1*(param.K3 + param.K1*param.K8)/( param.K3*param.tau_T );

param.scale_Kp = 1/param.Kp;

%% define model input
a = @(t) 0 + 1*(t>10);

%% initial conditions
S0 = zeros(2,1);

%% solve the model equations
tspan = linspace(0,100,1000);
[t,model_output] = ode45(@(t,y) ODE_set_parallel_structure(t,y,param,a),tspan,S0);

model_output(:,1) = param.scale_Kp*model_output(:,1);

dY_scaled_dt = diff(model_output(:,1))./diff(t);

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