%% Script used to simulate the step response a set of two coupled ODEs
%% that are used to simulate an inverse response without introducing da/dt
%% as an additional action in the dynamic model.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clearvars -except ans;%close all;

%% define model parameters
% model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response
param.K_2 = 1;     % gain of parallel process 2

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; % fraction time constant one

param.phi_3 = -0.7; % set fraction lead time constant

param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + param.phi_3; % calculate fraction time constant two

param.zero_location = -1/param.phi_3; % location of zero in overall transfer function

param.K_1 = (param.K_2*param.phi_1 - param.phi_3*param.K_2)/(param.phi_3-param.phi_2); % gain of parallel process 1

param.Kp = param.K_1 + param.K_2; % overall process gain

param.scale_Kp = 1/param.Kp;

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
plot(tspan,model_output(:,1),'b-','LineWidth',2); hold on;
set(gca,'FontSize',20);
xlabel('Time'); ylabel('y(t)');
xline(step_time,'k--');

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel('Time'); ylabel('a(t)');

set(gcf,'Color','w');