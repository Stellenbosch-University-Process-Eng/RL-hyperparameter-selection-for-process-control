function [t_out,X_out,v_actual] = simulate_three_tank_process(t_start, t_end, X_init, v, exogenous)

% --- Fixed model parameters ---
V    = exogenous.V;
FB = exogenous.FB;

% --- Unpack exogenous inputs ---
xA3_SP = exogenous.SP;
Kv = exogenous.Kv;

xA_A = exogenous.xA_A;
xA_B = exogenous.xA_B; % DV

% --- Bound the valve position to its physical limits ---
v_lb = 0;
v_ub = 1;
v_actual = max(v_lb,min(v_ub,v));

FA = Kv*v_actual; % flow rate of stream A

% --- ODE45 solver options ---
options = odeset('RelTol',  1e-6,  ...
                 'AbsTol',  1e-8,  ...
                 'MaxStep', (t_end - t_start) / 10);

% --- Integrate both states (liquid height and feedback error ---
[t_out, X_out] = ode45(@ode_rhs, [t_start, t_end], X_init, options);

    % --- Nested ODE function ---
    function dXdt = ode_rhs(~, X)
    % ode_rhs - Right-hand side of the tank model ODE.
    %
    % If v is at either bound, dI/dt is set to 0 to prevent
    % integrator windup while the control action is saturated.
        XA0 = ( FB*xA_B + FA*xA_A )/( FA + FB ); % mixing point balance
        
        tot_flow = FA + FB; % total flow to the system

        % A material balances over the three tanks
        dX1dt = ( tot_flow*(XA0 - X(1)) )/V;
        dX2dt = ( tot_flow*(X(1) - X(2)) )/V;
        dX3dt = ( tot_flow*(X(2) - X(3)) )/V;

        if v_actual == v_lb || v_actual == v_ub
            dI = 0; 
        else
            dI = xA3_SP - X(3);
        end

        dXdt = [dX1dt; dX2dt; dX3dt; dI];

    end 
end