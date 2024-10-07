function t63 = approximate_t63_underdamped_system(param)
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
    options = optimoptions('fsolve', 'Display', 'off'); % Display iteration info
    t63 = fsolve(f, x0, options);

end