function dYdt = ODE_set_second_order_tf(t,y,param,a)
    % Y(1) = y(t), the output of the transfer function model
    % Y(2) = dy(t)/dt, the first derivative of the transfer function model
    % output

    dY1dt = y(2);
    
    dY2dt = ( param.Kp*a(t) - 2*param.tau*param.xi*y(2) - y(1) )/(param.tau)^2;

    dYdt = [dY1dt,dY2dt]';

end