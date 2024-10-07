%% Code that solves C1=C2⋅exp(−C3x)⋅sin(C4x+C5) numerically and plots the solution.

clc;clear;close all;

% second-order transfer function key parameters
param.xi = 0.9;
param.tau = 10;

% Define constants C1, C2, C3, C4
C1 = 0.37;    
C2 = 1/sqrt(1-param.xi^2);    
C3 = param.xi/param.tau;  
C4 = sqrt(1-param.xi^2)/param.tau;
C5 = atan(sqrt(1-param.xi^2)/param.xi);

% Define the equation as an anonymous function
f = @(x) C1 - C2 * exp(-C3*x) * sin(C4*x + C5);

% Initial guess for x
x0 = 0.5;

% Solve numerically using fsolve
options = optimoptions('fsolve', 'Display', 'iter'); % Display iteration info
x_solution = fsolve(f, x0, options);

% Display the result
fprintf('The solution for x is: %.6f\n', x_solution);

% Visualization of the function
x_vals = linspace(0, x_solution, 1000); % Generate x values for plotting
y_vals = C1 - C2 * exp(-C3.*x_vals) .* sin(C3*x_vals + C4); % Compute y values

figure;
plot(x_vals, y_vals, 'b-', 'LineWidth', 2); % Plot the function
hold on;
plot(x_vals, zeros(size(x_vals)), 'k--'); % Add x-axis (y=0) reference line
xline(x_solution, 'r-', 'LineWidth', 2); % Vertical line at the solution
title('Numerical Solution and Visualization of the Function');
xlabel('x');
ylabel('f(x)');
legend('f(x) = C1 - C2*exp(-x)*sin(C3*x + C4)', 'y = 0', sprintf('Solution x = %.6f', x_solution));
grid on;
hold off;

set(gca,'FontSize',25); set(gcf,'Color','w');