
/// Simple macro for static assertion
/// 
/// # Examples
///
/// ```
/// # use rust_renderer::static_assert;
/// // success
/// static_assert!(true, 1+1==2);
/// ```
///
/// ```compile_fail
/// # use rust_renderer::static_assert;
/// // fail
/// static_assert!(false);
/// static_assert!(false, true);
/// ```
#[macro_export]
macro_rules! static_assert {
    ($($e:expr),+) => {
        $(
            const _: () = assert!($e);
        )+
    };
}

