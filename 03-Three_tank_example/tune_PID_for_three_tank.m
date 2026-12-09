function [tuning,FOPTD_mod] = tune_PID_for_three_tank(exogenous)

v_SS = exogenous.v_SS;

% obtain model steady state for control action matching tuning.Ib; E = I = 0
% initial guesses.
% NOTE: initial integral error should be zero
X_SS_guess = [1.0;        % Tank 1 concentration
              0.0;        % Tank 2 concentration
              0.0;        % Tank 3 concentration
              0.0];       % Tank 4 concentration   

t_ss_start = 0; % start time for determining steady state
t_ss_end = 1e4; % end time for determining steady state
[~, X_det_SS, ~] = simulate_three_tank_process(t_ss_start,t_ss_end,X_SS_guess,v_SS,exogenous);

% define initial states
X_init = [X_det_SS(end,1);  % concentration in tank 1    
           X_det_SS(end,2); % concentration in tank 2
           X_det_SS(end,3); % concentration in tank 3
           0];              % integral error

exogenous.xA3_SP = X_det_SS(end,3); % update initial SP to match steady state

%% step test
t_start = 0;
t_end = 100;

MV_step = 0.1;

u_apply = v_SS + MV_step;

[t_out, X_out, ~] = simulate_three_tank_process(t_start,t_end,X_init,u_apply,exogenous);

    %% estimate time constant
    y0 = X_out(1,3);          % Initial value
    yss = X_out(end,3);       % Steady-state value
    
    y28 = y0 + 0.28*(yss - y0);
    y63 = y0 + 0.63*(yss - y0);
    
    t28 = interp1(X_out(:,3),t_out,y28);
    t63 = interp1(X_out(:,3),t_out,y63);
    
    FOPTD_mod.tau = 1.5*(t63 - t28);           % time constant
    FOPTD_mod.Kp = (yss - y0)/MV_step;         % step change in MV = 0.1
    FOPTD_mod.deadTime = t63 - FOPTD_mod.tau;  

    FOPTD_mod.char_time = FOPTD_mod.tau + FOPTD_mod.deadTime;

    %%
    tuning.tau_c = FOPTD_mod.char_time; % desired closed-loop time constant (equivalent to tau_c' = 1)
    tuning.tau_c_prime = tuning.tau_c/FOPTD_mod.char_time;  % dimensionless desired closed-loop time constant

    % calculate dimensionless numbers
    FOPTD_mod.phi_0 = FOPTD_mod.deadTime/FOPTD_mod.char_time; % dimensionless dead time
    FOPTD_mod.phi_1 = FOPTD_mod.tau/FOPTD_mod.char_time;      % dimensionless time constant

    % dimensionless PID parameters
    tuning.K_c_dimless = ( ( FOPTD_mod.phi_1 + FOPTD_mod.phi_0/2 )/( tuning.tau_c_prime + FOPTD_mod.phi_0/2 ) )/FOPTD_mod.Kp;
    tuning.T_I_dimless = FOPTD_mod.phi_1 + FOPTD_mod.phi_0/2;
    tuning.T_D_dimless = FOPTD_mod.phi_1*FOPTD_mod.phi_0/( 2*FOPTD_mod.phi_1 + FOPTD_mod.phi_0 );

    % convert PID parameters to dimensional form
    tuning.K_c = tuning.K_c_dimless; % since characteristic time doesn't affect Kp
    tuning.T_I = tuning.T_I_dimless*FOPTD_mod.char_time; 
    tuning.T_D = tuning.T_D_dimless*FOPTD_mod.char_time;

    % % controller gain
    % tuning.K_c = ( ( FOPTD_mod.tau + FOPTD_mod.deadTime/2 )/( tuning.tau_c + FOPTD_mod.deadTime/2 ) )/FOPTD_mod.Kp;
    % % integral time
    % tuning.T_I = FOPTD_mod.tau + FOPTD_mod.deadTime/2;
    % % derivative time
    % tuning.T_D = FOPTD_mod.tau*FOPTD_mod.deadTime/( 2*FOPTD_mod.tau + FOPTD_mod.deadTime );

    %% plot
    figure
    % display process reaction curve of third-order model
    plot(t_out,X_out(:,3),'b-','LineWidth',3);
    xlabel('Time (min)'); ylabel('x_A_3'); hold on;
    set(gca,'FontSize',20,'FontName','Times New Roman');

    % display process reaction curve of FOPTD approximation
    s = tf('s');
    G = FOPTD_mod.Kp*exp(-FOPTD_mod.deadTime*s)/(FOPTD_mod.tau*s + 1);

    [y_FOPTD,t_FOPTD] = step(MV_step*G); % FOPTD model output (deviation variables)

    plot(t_FOPTD,y_FOPTD + y0,'b--','LineWidth',3);

    lgnd = legend('Third order','FOPTD','TextColor','k');
    lgnd.Color = 'w';


    set(gcf, 'Color', 'white');
    axesHandles = findall(gcf, 'Type', 'axes');
    for i = 1:length(axesHandles)
        ax = axesHandles(i);
        set(ax, 'XColor', 'black', 'YColor', 'black', 'ZColor', 'black', ...
                'Color',  'white', 'GridColor', 'black', 'GridAlpha', 0.15);
    end


end