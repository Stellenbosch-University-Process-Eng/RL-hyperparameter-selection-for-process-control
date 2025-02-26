%% Code used to plot the gain margin of an underdamped, second-order process
%% as a function of the fraction dead time and the damping coefficient.
%% Name: Edward Bras
%% Date: 2025-02-24
clc;clear;close all;
warning('off','all');

%% initialise dimensionless groups
% dynamic model's parameters
param.Kp = 1;
param.tau = 10; 
param.t63_func = @(tau,xi) -(tau./xi).*log((1-0.63).*sqrt(1-xi.^2));

resolution = 100; % N used in NxN grid over which to evaluate gain margins
xi_range = linspace(0.1,0.9,resolution);
phi_range = linspace(0,0.9,resolution);

[XI,PHI] = meshgrid(xi_range,phi_range); % grid of damping coefficients and dead time fractions
GM_mat = zeros(size(XI)); % initialise a matrix of zeros which will be used to store the GM corresponding to different process model parameter sets

for i = 1:1:size(xi_range,2)
    for j = 1:1:size(phi_range,2)

        xi_current = XI(i,j);
        PHI_current = PHI(i,j);

        param.dead_time_applied = -1*(param.tau/xi_current)*log( 0.37*sqrt(1-xi_current^2) )/( 1 - PHI_current ); %149.89;
        param.t_63_without_dead_time = param.t63_func(param.tau,xi_current);
        param.char_time = param.dead_time_applied + param.t_63_without_dead_time;

        param.g = 1 - ( (param.dead_time_applied+param.tau)/(param.char_time) );
        param.Dimless_time_constant = 1 - PHI_current - param.g;

        %% determine gain margin
        % create transfer function model 
        Gp = tf([0 param.Kp],[param.Dimless_time_constant^2,2*xi_current*param.Dimless_time_constant,1],'InputDelay',PHI_current);
        
        % determine gain margin corresponding to the current parameter set
        [GM_mat(i,j),~] = margin(Gp);

    end
    
    fprintf('\n Current outer loop index = %d.\n',i);

end

%% plot gain margin as a function of the process model's parameter space
figure
surf(XI,PHI,GM_mat);
xlabel('\xi (-)'); ylabel('\phi_0 (-)'); zlabel('GM (dB)');
set(gcf,'Color','w'); set(gca,'FontSize',25); axis tight;