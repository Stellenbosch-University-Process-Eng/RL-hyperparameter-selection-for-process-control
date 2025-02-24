%% Code used to plot the gain margin of an underdamped, second-order process
%% as a function of the fraction dead time and the damping coefficient.
%% Name: Edward Bras
%% Date: 2025-02-24

%% initialise dimensionless groups
% dynamic model's parameters
param.Kp = 1;
param.tau = 10;

param.Dimless_dead_time = 0.7;  
param.xi = 0.5; 

param.t63_func = @(tau,xi) -(tau./xi).*log((1-0.63).*sqrt(1-xi.^2));

param.dead_time_applied = -1*(param.tau/param.xi)*log( 0.37*sqrt(1-param.xi^2) )/( 1 - param.Dimless_dead_time ); %149.89;
param.t_63_without_dead_time = param.t63_func(param.tau,param.xi);
param.char_time = param.dead_time_applied + param.t_63_without_dead_time;

param.g = 1 - ( (param.dead_time_applied+param.tau)/(param.char_time) );
param.Dimless_time_constant = 1 - param.Dimless_dead_time - param.g;