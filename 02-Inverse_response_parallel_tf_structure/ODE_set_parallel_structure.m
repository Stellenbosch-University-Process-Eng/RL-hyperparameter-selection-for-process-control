function dYdt = ODE_set_parallel_structure(t,y,param,a)
    % Y(1) = output 1, the controlled variable
    % Y(2) = output 2
    
    dY1dt = ( param.K1*y(2) + param.K3*a(t) - y(1) )/param.tau_A;

    dY2dt = ( param.K6*y(1) + param.K8*a(t) - y(2) )/param.tau_T;

    dYdt = [dY1dt,dY2dt]';

end