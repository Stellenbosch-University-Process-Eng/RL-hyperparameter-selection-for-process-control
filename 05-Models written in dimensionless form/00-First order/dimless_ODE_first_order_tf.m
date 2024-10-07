function dYdt = dimless_ODE_first_order_tf(t,y,param,a)
    % y is the output of the transfer function model
    dYdt = ( param.Kp*param.char_time*a(t-param.Dimless_dead_time) - param.char_time*y(1) )/param.tau;

end