function dMdt = Dimless_ODE_set_parallel_structure(t,y,param,a)
    % Y(1) = the controlled variable
    % Y(2) = intermediate variable (y1(t))
    
    dYdt = ( (param.K_1/param.phi_1) + (param.K_2/param.phi_2) )*a(t-param.phi_0) + ( (1/param.phi_2) - (1/param.phi_1) )*y(2) - (y(1)/param.phi_2);

    dY1dt = (1/param.phi_1)*( param.K_1*a(t-param.phi_0) - y(2) );

    dMdt = [dYdt,dY1dt]';


end