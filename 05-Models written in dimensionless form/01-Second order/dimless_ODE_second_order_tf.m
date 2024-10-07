function dYdt = dimless_ODE_second_order_tf(t,y,param,a)
    % y(1) - CV
    % y(2) - dCV/dt
    
    dy1dt = y(2);

    dy2dt = ( param.Kp*a(t - param.Dimless_dead_time) - y(1) - ( 2*param.tau/( param.char_time ) )*param.xi*y(2) )/( param.tau/( param.char_time ) )^2;


    dYdt = [dy1dt,dy2dt]';

end