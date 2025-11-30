function promote_type_dense(args...)
    T = promote_type(args...)
    return typeof(inv(one(T)))
end
