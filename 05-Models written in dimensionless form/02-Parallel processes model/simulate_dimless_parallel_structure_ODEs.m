%% Script used to simulate the step response a set of two coupled ODEs
%% that are used to simulate an inverse response without introducing da/dt
%% as an additional action in the dynamic model.
%% Name: Edward Bras
%% Date: 2024-09-02
clc;clearvars -except ans;%close all;

%% define model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; %0.49; % fraction time constant one

param.phi_3 = -0.5;%-0.5; % set fraction lead time constant

param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + param.phi_3; % calculate fraction time constant two

param.zero_location = -1/param.phi_3; % location of zero in overall transfer function

param.K_1 = (param.phi_3 - param.phi_1)/(param.phi_2 - param.phi_1); % gain of parallel process 1
param.K_2 = 1 - param.K_1; % gain of parallel process 2

param.Kp = param.K_1 + param.K_2; % overall process gain

%% define model input
step_time = 10;
a = @(t) 0 + 1*(t>step_time);

%% initial conditions
S0 = zeros(2,1);

%% solve the model equations
tspan = linspace(0,50,1000);
[t,model_output] = ode45(@(t,y) Dimless_ODE_set_parallel_structure(t,y,param,a),tspan,S0);

model_output(:,1) = model_output(:,1);

dY_scaled_dt = diff(model_output(:,1))./diff(t);

%% plots
subplot(1,2,1)
plot(tspan,model_output(:,1),'k-','LineWidth',2); hold on;
set(gca,'FontSize',20);
xlabel("t' (-)"); ylabel("y(t')");
xline(step_time,'k--');
yline(0,'k--');
ylim([-1.01,1.01]);

set(gca,'FontName','Times New Roman');

title(sprintf('\\phi_3 = %.1f',param.phi_3),'FontWeight','normal');

subplot(1,2,2)
plot(tspan,a(tspan),'k-','LineWidth',2);
set(gca,'FontSize',20);
xlabel("t' (-)"); ylabel("a(t')");
yline(0,'k--');
ylim([-1.01,1.01]);

set(gcf,'Color','w');

set(gca,'FontName','Times New Roman');