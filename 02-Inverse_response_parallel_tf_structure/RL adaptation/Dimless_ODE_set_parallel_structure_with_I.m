function dMdt = Dimless_ODE_set_parallel_structure_with_I(t,y,param,a)
    % Y(1) = the controlled variable
    % Y(2) = intermediate variable (y1(t))
    
    dIntdt = SP - y(1); % feedback error = derivative of the integrated error

    action_gain_Y_eq = (param.K_1*param.tau_2 + param.K_2*param.tau_1)/param.tau_1;
    Y_1_to_Y_gain = (param.tau_1 - param.tau_2)/param.tau_1;

    dYdt = (param.char_time/param.tau_2)*( action_gain_Y_eq*a(t-param.Dimless_dead_time) + Y_1_to_Y_gain*y(2) - y(1) );

    dY1dt = (param.char_time/param.tau_1)*( param.K_1*a(t-param.Dimless_dead_time) - y(2) );

    dMdt = [dYdt,dY1dt,dIntdt]';


end