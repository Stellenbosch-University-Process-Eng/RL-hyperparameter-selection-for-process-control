function dYdt = ODE_first_order_tf(t,y,param,a)
    % y is the output of the transfer function model
    dYdt = ( param.Kp*a(t-param.dead_time) - y(1) )/param.tau;
end