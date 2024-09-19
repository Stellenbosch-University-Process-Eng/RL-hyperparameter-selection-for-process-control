function dYdt = ODE_set_parallel_structure_with_I(t,y,param,a,SP)
    % Y(1) = output 1, the controlled variable
    % Y(2) = output 2
    % Y(3) = scaled output 1 (ensures unit gain after adjusting zero
    % location)

    Y3 = param.scale_Kp*y(1); % scaled process output

    dIntdt = SP - Y3;%y(1);

    dY1dt = ( param.K1*y(2) + param.K3*a - y(1) )/param.tau_A;

    dY2dt = ( param.K6*y(1) + param.K8*a - y(2) )/param.tau_T;

    dYdt = [dY1dt,dY2dt,dIntdt]';

end