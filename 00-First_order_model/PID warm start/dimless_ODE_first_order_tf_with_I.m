function dYdt = dimless_ODE_first_order_tf_with_I(t,y,param,a,SP)
    % y is the output of the transfer function model
    dIntdt = SP - y(1); % feedback error = the derivative of the integrated error

    dYdt = ( param.Kp*param.char_time*a - param.char_time*y(1) )/param.tau;

    dYdt = [dYdt,dIntdt]';

end