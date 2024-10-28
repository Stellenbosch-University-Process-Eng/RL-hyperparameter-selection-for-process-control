% Function that finds the dead time and time constants tau_1 and tau_2 that
% ensure that the dimensionless parameters phi1 (fraction dead time) and
% phi2 (fraction tau_1) take specified values for a specified value of
% phi_4 (fraction lead time constant).  After optimisation, the gain K_1
% corresponding to the optimum tau_z is calculated.
function [dead_time,tau_1,tau_2,tauz,K_1,phi] = initialise_parallel_processes_model(x0,phi_4,target_phi)
    
    % Define the objective function (sum of squared errors)
    objective = @(x) sum((calculate_phi(x, phi_4) - target_phi).^2);
    
    % Constraints
    lb = [0, 0, 0]; % Lower bounds: theta >= 0, tau1 > 0, tau2 > 0
    ub = [10,10,10]; % No upper bounds specified
    
    % Run fmincon optimization
    options = optimoptions('fmincon', 'Display', 'iter',...
                        'OptimalityTolerance', 1e-10, ...
                        'StepTolerance', 1e-10, ...
                        'FunctionTolerance', 1e-10);
    [x_opt, ~] = fmincon(objective, x0, [], [], [], [], lb, ub, [], options);

    dead_time = x_opt(1);
    tau_1 = x_opt(2);
    tau_2 = x_opt(3);

    % calculate values of tauz, K1, phi1, phi2, and phi3
    tauz = (phi_4 / (1 + phi_4)) * (dead_time + tau_1 + tau_2);
    K_1 = ( -1*tauz*tau_1 + tau_1^2 )/( tauz*tau_2 + tauz*( tau_1 - tau_2 ) - tau_1*tau_2 );
    
    phi = calculate_phi([dead_time,tau_1,tau_2], phi_4);

    %% functions
    % Nested function to calculate phi values
    function phi = calculate_phi(x, phi_4)
        theta = x(1);
        tau1 = x(2);
        tau2 = x(3);
    
        % Step 3: Calculate tau_z
        tau_z = (phi_4 / (1 + phi_4)) * (theta + tau1 + tau2);
    
        % Step 4-6: Calculate phi_1, phi_2, phi_3
        denominator = theta + tau1 + tau2 - tau_z;
        phi_1 = theta / denominator;
        phi_2 = tau1 / denominator;
    
        % Output phi values
        phi = [phi_1, phi_2];
    end

end