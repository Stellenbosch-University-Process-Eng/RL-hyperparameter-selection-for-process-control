function dMdt = Dimless_ODE_set_parallel_structure_with_I(t,y,param,a,SP)
    % Y(1) = the controlled variable
    % Y(2) = intermediate variable (y1(t))

    dIntdt = SP - y(1); % feedback error = derivative of integrated error
    
    dYdt = ( (param.K_1/param.phi_1) + (param.K_2/param.phi_2) )*a + ( (1/param.phi_2) - (1/param.phi_1) )*y(2) - (y(1)/param.phi_2);

    dY1dt = (1/param.phi_1)*( param.K_1*a - y(2) );

    dMdt = [dYdt,dY1dt,dIntdt]';


end