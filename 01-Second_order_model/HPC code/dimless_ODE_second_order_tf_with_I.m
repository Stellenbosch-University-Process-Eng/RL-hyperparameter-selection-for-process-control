function dYdt = dimless_ODE_second_order_tf_with_I(t,y,param,a,SP)
    % y(1) - CV
    % y(2) - dCV/dt

    dIntdt = SP - y(1); % feedback error = derivative of the integrated error
    
    dy1dt = y(2);

    dy2dt = ( param.Kp*a - y(1) - ( 2*param.tau/( param.char_time ) )*param.xi*y(2) )/( param.tau/( param.char_time ) )^2;


    dYdt = [dy1dt,dy2dt,dIntdt]';

end