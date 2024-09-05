function dYdt = ODE_set_second_order_tf_with_I(t,y,param,a,SP)
    % Y(1) = y(t), the output of the transfer function model
    % Y(2) = dy(t)/dt, the first derivative of the transfer function model
    % output

    dIntdt = SP - y(1); % feedback error = derivative of the integrated error

    dY1dt = y(2);
    
    dY2dt = ( param.Kp*a - 2*param.tau*param.xi*y(2) - y(1) )/(param.tau)^2;

    dYdt = [dY1dt,dY2dt,dIntdt]';

end