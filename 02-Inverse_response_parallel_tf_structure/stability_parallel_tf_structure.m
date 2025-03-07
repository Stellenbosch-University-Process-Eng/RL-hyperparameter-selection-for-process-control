%% Code used to plot the gain margin of the parallel processes model as a function
%% of zero location for a fixed fraction dead time and phi_1 (time constant fraction
%% of parallel process one).
%% Name: Edward Bras
%% Date: 2025-03-07
clc;clear;close all;
warning('off','all');

%% define model parameters
% model parameters
param.t_63 = 1;    % t63 time used to scale the speed of process response
param.K_2 = 1;     % gain of parallel process 2

param.phi_0 = 0;   % set fraction dead time
param.phi_1 = 0.1; % fraction time constant one

param.K_after_scaling = 1; % gain (after scaling)

%% define variables for gain margin evaluation and storage
resolution = 100; % number of data points over which to evaluate the gain margin
phi_3_range = linspace(-0.7,0,resolution); % range of phi_3 values
GM_vec = zeros(size(phi_3_range));

%% evaluate gain margin
for i = 1:1:size(phi_3_range,2)
    phi_3_current = phi_3_range(i);

    param.phi_2 = param.t_63 - param.phi_0 - param.phi_1 + phi_3_current; % calculate fraction time constant two

    param.zero_location = -1/phi_3_current; % location of zero in overall transfer function

    %% determine gain margin
    % create transfer function model
    Gp = tf([param.K_after_scaling*phi_3_current param.K_after_scaling],[param.phi_1*param.phi_2 (param.phi_1 + param.phi_2) 1],'InputDelay',param.phi_0);

    % determine gain margin corresponding to the current parameter set
    GM_vec(i) = margin(Gp);

end

%% plot gain margin as a function of the process model's parameter space
figure
plot(phi_3_range,GM_vec,'k-','LineWidth',2);
xlabel('\phi_3 (-)'); ylabel('Gain Margin');
set(gcf,'Color','w'); set(gca,'FontSize',25);